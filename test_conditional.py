import os
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils.misc import *
from utils.dataset_robocasa import RoboCasaPairs
from models.autoencoder_conditional import ConditionalAutoEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='./results_conditional', help='Output directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to generate')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--flexibility', type=float, default=0.0, help='Sampling flexibility')
    args = parser.parse_args()

    # Load model
    print(f'Loading checkpoint from {args.ckpt}')
    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = ConditionalAutoEncoder(ckpt['args']).to(args.device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    loss_type = getattr(ckpt['args'], 'loss_type', 'diffusion')
    print(f'Model loaded. Encoder: {ckpt["args"].encoder}, Loss: {loss_type}')

    # Load dataset
    # test_dset = RoboCasaPairs(args.dataset_path, split='test')
    test_dset = RoboCasaPairs(args.dataset_path, split='train') # NOTE: for debugging
    test_loader = DataLoader(test_dset, batch_size=1, shuffle=False, num_workers=0)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print(f'Generating {args.num_samples} samples...')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc='Generate')):
            if i >= args.num_samples:
                break

            target_xyz = batch['target_xyz'].to(args.device)
            counts = batch['counts'][0].numpy()

            if ckpt['args'].encoder == 'pointnet':
                encoder_input = batch['encoder_input'].to(args.device)  # (1, N, 4)
            else:
                pos = batch['condition_xyz'].to(args.device)  # (1, N, 3)
                x = batch['condition_id'].to(args.device)     # (1, N, 1)
                encoder_input = {'pos': pos, 'x': x}

            # Generate point cloud
            if loss_type == 'chamfer':
                generated = model.predict(encoder_input)
            else:
                code = model.encode(encoder_input)
                generated = model.decode(code, target_xyz.size(1), flexibility=args.flexibility)
            
            # Convert to numpy
            generated_np = generated[0].cpu().numpy()  # (N, 3)
            target_np = target_xyz[0].cpu().numpy()    # (N, 3)
            
            # Split by counts
            point_cloud_npz = {}
            for i, target_N in enumerate(counts):
                target_xyz_i = target_np[:target_N]
                generated_i = generated_np[:target_N]
            
                point_cloud_npz = {
                    f'generated_{i}': generated_i,
                    f'target_{i}': target_xyz_i
                }

            # Save as .npz files
            np.savez(f'{args.output_dir}/sample_{i:03d}_generated_target.npz', **point_cloud_npz)
            
    print(f'Generated samples saved to {args.output_dir}')


if __name__ == '__main__':
    main()
