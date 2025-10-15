import os
import h5py
import torch
from torch.utils.data import Dataset


class RoboCasaPairs(Dataset):
    """
    Loads conditional pairs for RoboCasa PnP:
      - condition_xyz: (B, N, 3)
      - condition_id:  (B, N, 1)
      - target_xyz:    (B, N, 3)
      - counts:        (B, 3)
    Returns per item:
      - encoder_input: (N, 4) [xyz + id]
      - target_xyz:    (N, 3)
      - counts:        (3,)
    """

    def __init__(self, path: str, split: str = 'train', transform=None):
        super().__init__()
        assert os.path.exists(path), path
        assert split in ('train', 'val', 'test')
        self.path = path
        self.split = split
        self.transform = transform

        # Open file handle lazily to support multiprocessing DataLoader
        self._f = None
        self.length = 0
        self._split_exists = False
        
        with h5py.File(self.path, 'r') as f:
            try:
                grp = f['robocasa_pnp'][self.split]
                self.length = grp['condition_xyz'].shape[0]
                self._split_exists = True
            except KeyError:
                # Split doesn't exist, keep length=0 and _split_exists=False
                pass

    def _require_file(self):
        if self._f is None:
            self._f = h5py.File(self.path, 'r')

    def __len__(self):
        return self.length
    
    def exists(self):
        """Check if the split exists in the dataset."""
        return self._split_exists

    def __getitem__(self, idx: int):
        if not self._split_exists:
            raise IndexError(f"Split '{self.split}' does not exist in dataset")
        self._require_file()
        grp = self._f['robocasa_pnp'][self.split]
        cond_xyz = grp['condition_xyz'][idx]   # (N,3)
        cond_id  = grp['condition_id'][idx]    # (N,1)
        targ_xyz = grp['target_xyz'][idx]      # (N,3)
        counts   = grp['counts'][idx]          # (3,)

        encoder_input = torch.from_numpy(
            (cond_xyz.astype('float32'))
        )
        id_feat = torch.from_numpy(cond_id.astype('float32'))
        encoder_input = torch.cat([encoder_input, id_feat], dim=-1)  # (N,4)

        data = {
            'encoder_input': encoder_input,                 # (N,4)
            'condition_xyz': torch.from_numpy(cond_xyz.astype('float32')),  # (N,3)
            'condition_id': torch.from_numpy(cond_id.astype('float32')),    # (N,1)
            'target_xyz': torch.from_numpy(targ_xyz.astype('float32')),  # (N,3)
            'counts': torch.from_numpy(counts.astype('int32')),          # (3,)
        }

        if self.transform is not None:
            data = self.transform(data)

        return data


