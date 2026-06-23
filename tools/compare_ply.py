from plyfile import PlyData
import sys
import numpy as np

def stats(ply_path):
    ply = PlyData.read(ply_path)
    v = ply['vertex']
    xyz = np.vstack([v['x'], v['y'], v['z']]).T
    print(f"File: {ply_path}")
    print(f"Points: {xyz.shape[0]}")
    print(f"X range: {xyz[:,0].min()} .. {xyz[:,0].max()}")
    print(f"Y range: {xyz[:,1].min()} .. {xyz[:,1].max()}")
    print(f"Z range: {xyz[:,2].min()} .. {xyz[:,2].max()}")
    if 'red' in v.dtype.names:
        rgb = np.vstack([v['red'], v['green'], v['blue']]).T
        print(f"RGB (uint8) min/max: {rgb.min(axis=0)} / {rgb.max(axis=0)}")
    else:
        # try to find numeric color-like fields
        cols = [n for n in v.dtype.names if n in ('r','g','b','red','green','blue')]
        if cols:
            print("Found color fields:", cols)
    print('---')

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python tools/compare_ply.py <orig.ply> <generated.ply>")
        sys.exit(1)
    stats(sys.argv[1])
    stats(sys.argv[2])
