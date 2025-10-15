import os
import argparse
import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils.misc import *
from utils.data import *
from utils.transform import *
from utils.dataset_robocasa import RoboCasaPairs
from models.autoencoder_conditional import ConditionalAutoEncoder
from models.common import get_linear_scheduler


parser = argparse.ArgumentParser()
# Model arguments
parser.add_argument('--latent_dim', type=int, default=256)
parser.add_argument('--num_steps', type=int, default=200)
parser.add_argument('--beta_1', type=float, default=1e-4)
parser.add_argument('--beta_T', type=float, default=0.05)
parser.add_argument('--sched_mode', type=str, default='linear')
parser.add_argument('--residual', type=eval, default=True, choices=[True, False])
parser.add_argument('--encoder', type=str, default='pointnet', choices=['pointnet', 'pointcnn'])
parser.add_argument('--input_dim', type=int, default=4)
parser.add_argument('--loss_type', type=str, default='diffusion', choices=['diffusion', 'chamfer'])
parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')

# Data
parser.add_argument('--dataset_path', type=str, required=True)
parser.add_argument('--train_batch_size', type=int, default=32)
parser.add_argument('--val_batch_size', type=int, default=32)

# Optimizer and scheduler
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--weight_decay', type=float, default=0)
parser.add_argument('--max_grad_norm', type=float, default=10)
parser.add_argument('--end_lr', type=float, default=1e-4)
parser.add_argument('--sched_start_epoch', type=int, default=150*THOUSAND)
parser.add_argument('--sched_end_epoch', type=int, default=300*THOUSAND)

# Training
parser.add_argument('--seed', type=int, default=2020)
parser.add_argument('--logging', type=eval, default=True, choices=[True, False])
parser.add_argument('--log_root', type=str, default='./logs_cond')
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--max_iters', type=int, default=200000)
parser.add_argument('--val_freq', type=int, default=1000)
parser.add_argument('--tag', type=str, default=None)
parser.add_argument('--num_inspect_batches', type=int, default=1)
parser.add_argument('--num_inspect_pointclouds', type=int, default=4)
args = parser.parse_args()
seed_all(args.seed)

# Logging
if args.logging:
    log_dir = get_new_log_dir(args.log_root, prefix='COND_', postfix='_' + args.tag if args.tag is not None else '')
    logger = get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    ckpt_mgr = CheckpointManager(log_dir)
else:
    logger = get_logger('train', None)
    writer = BlackHole()
    ckpt_mgr = BlackHole()
logger.info(args)

# Dataset
logger.info('Loading datasets...')
train_dset = RoboCasaPairs(args.dataset_path, split='train')
val_dset = RoboCasaPairs(args.dataset_path, split='val')
train_iter = get_data_iterator(DataLoader(
    train_dset,
    batch_size=args.train_batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
))
if val_dset.exists():
    val_loader = DataLoader(val_dset, batch_size=args.val_batch_size, num_workers=0)
else:
    logger.info('Validation split not found, skipping validation')
    val_loader = None

# Model
logger.info('Building model...')
if args.resume is not None:
    logger.info(f'Resuming from checkpoint: {args.resume}')
    ckpt = torch.load(args.resume, map_location=args.device)
    model = ConditionalAutoEncoder(ckpt['args']).to(args.device)
    model.load_state_dict(ckpt['state_dict'])
    # Get starting iteration from checkpoint filename (format: ckpt_SCORE_STEP.pt)
    import re
    match = re.search(r'_(\d+)\.pt$', args.resume)
    start_it = int(match.group(1)) + 1 if match else 1
    logger.info(f'Resuming from iteration {start_it}')
else:
    model = ConditionalAutoEncoder(args).to(args.device)
    start_it = 1
logger.info(repr(model))

# Optimizer and scheduler
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = get_linear_scheduler(
    optimizer,
    start_epoch=args.sched_start_epoch,
    end_epoch=args.sched_end_epoch,
    start_lr=args.lr,
    end_lr=args.end_lr,
)

# Restore optimizer and scheduler state if resuming
if args.resume is not None and 'others' in ckpt:
    if 'optimizer' in ckpt['others']:
        optimizer.load_state_dict(ckpt['others']['optimizer'])
        logger.info('Optimizer state restored')
    if 'scheduler' in ckpt['others']:
        scheduler.load_state_dict(ckpt['others']['scheduler'])
        logger.info('Scheduler state restored')


def train(it):
    batch = next(train_iter)
    target_xyz = batch['target_xyz'].to(args.device)         # (B,N,3)

    if args.encoder == 'pointnet':
        encoder_input = batch['encoder_input'].to(args.device)   # (B,N,4)
    else:
        # PointCNN: use id feature as x and 3D coords as pos
        pos = batch['condition_xyz'].to(args.device)             # (B,N,3)
        x = batch['condition_id'].to(args.device)                # (B,N,1)
        encoder_input = {'pos': pos, 'x': x}

    optimizer.zero_grad()
    model.train()
    loss = model.get_loss(target_xyz, encoder_input)
    loss.backward()
    grad_norm = clip_grad_norm_(model.parameters(), args.max_grad_norm)
    optimizer.step()
    scheduler.step()

    logger.info('[Train] Iter %06d | Loss %.6f | Grad %.4f ' % (it, loss.item(), float(grad_norm)))
    writer.add_scalar('train/loss', loss, it)
    writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
    writer.add_scalar('train/grad_norm', grad_norm, it)
    writer.flush()


@torch.no_grad()
def validate(it):
    model.eval()
    losses = []
    for batch in tqdm(val_loader, desc='Validate'):
        target_xyz = batch['target_xyz'].to(args.device)
        if args.encoder == 'pointnet':
            encoder_input = batch['encoder_input'].to(args.device)
        else:
            pos = batch['condition_xyz'].to(args.device)
            x = batch['condition_id'].to(args.device)
            encoder_input = {'pos': pos, 'x': x}
        loss = model.get_loss(target_xyz, encoder_input)
        losses.append(loss.item())
    val_loss = float(sum(losses) / max(1, len(losses)))
    logger.info('[Val] Iter %06d | Loss %.6f' % (it, val_loss))
    writer.add_scalar('val/loss', val_loss, it)
    writer.flush()
    return val_loss


@torch.no_grad()
def validate_inspect(it):
    """Visualize generated point clouds during training"""
    model.eval()
    for i, batch in enumerate(tqdm(val_loader, desc='Inspect')):
        target_xyz = batch['target_xyz'].to(args.device)
        
        if args.encoder == 'pointnet':
            encoder_input = batch['encoder_input'].to(args.device)
        else:
            pos = batch['condition_xyz'].to(args.device)
            x = batch['condition_id'].to(args.device)
            encoder_input = {'pos': pos, 'x': x}
        
        # Generate point clouds from the condition
        if args.loss_type == 'chamfer':
            generated = model.predict(encoder_input)
        else:
            code = model.encode(encoder_input)
            generated = model.decode(code, target_xyz.size(1), flexibility=0.0)
        
        # Log to TensorBoard
        writer.add_mesh('val/generated_pointcloud', generated[:args.num_inspect_pointclouds], global_step=it)
        writer.add_mesh('val/target_pointcloud', target_xyz[:args.num_inspect_pointclouds], global_step=it)
        
        if i >= args.num_inspect_batches:
            break
    
    writer.flush()
    logger.info('[Inspect] Generated samples logged to TensorBoard')


logger.info('Start training...')
try:
    it = start_it
    while it <= args.max_iters:
        train(it)
        if it % args.val_freq == 0 or it == args.max_iters:
            if val_loader is not None:
                with torch.no_grad():
                    val_loss = validate(it)
                    validate_inspect(it)
            else:
                val_loss = np.inf
            opt_states = {
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }
            ckpt_mgr.save(model, args, val_loss, others=opt_states, step=it)
        it += 1
except KeyboardInterrupt:
    logger.info('Terminating...')


