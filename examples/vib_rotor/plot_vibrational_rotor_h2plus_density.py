"""Animate saved H2+ density planes and their alignment and field traces."""

import argparse
from pathlib import Path

from born_oppenheimer_dynamics._density_movie_render import render_density_movie


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Input NPZ frame archive")
    parser.add_argument("output", type=Path, help="Output .mov, .mp4, or .gif")
    parser.add_argument("--fps", type=int, default=15, help="Playback frames per second")
    args = parser.parse_args()
    try:
        render_density_movie(args.frames, args.output, fps=args.fps)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
