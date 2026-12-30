"""Reopen a saved run in a rotatable/zoomable Matplotlib 3D figure."""
import argparse
import matplotlib.pyplot as plt
from output import load_run,plot_run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    args=parser.parse_args()
    result,terrain_map=load_run(args.directory)
    plot_run(result,terrain_map)
    plt.show()
