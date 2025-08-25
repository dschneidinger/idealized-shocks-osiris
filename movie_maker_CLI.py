import os
from pathlib import Path
import osh5vis
import osh5io
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
import argparse
import subprocess

# I don't really know if I need to make this into a class, but it makes life easier, especially with the multiprocessing
class CLI_MovieMaker:
    """
    Command Line Interface that makes it easy to generate movies from OSIRIS data.

    There isn't a ton of functionality to fine-tune the movies
    but it's intended to be used to just immediately get a feel for whether the simulation broke or not.

    Attributes:
        root_dir (Path): The root directory containing OSIRIS data. This should point to the MS directory.
        gyrotime (float): Inverse gyrofrequency in OSIRIS units.
        dpi (int): Dots per inch for the output images.
        spatial_bounds (list): Spatial bounds for the data to be plotted, in the format [idx_min, idx_max, idy_min, idy_max].
    """
    def __init__(self, root_dir=None):
        self.root_dir = Path(root_dir)
        self.gyrotime = None
        self.dpi = 100
        self.spatial_bounds = [0, -1, 0, -1]  # [x_min, x_max, y_min, y_max]

    def _set_root_dir(self, path):
        self.root_dir = Path(path).resolve()
        if not self.root_dir.is_dir():
            raise ValueError(f"The provided path {self.root_dir} is not a valid directory.")

    def _set_gyrotime(self, gyrotime):
        self.gyrotime = gyrotime

    def _set_dpi(self, dpi):
        if not isinstance(dpi, int) or dpi <= 0:
            raise ValueError("DPI must be a positive integer.")
        self.dpi = dpi
        
    def _set_spatial_bounds(self, spatial_bounds = [0, -1, 0, -1]):
        if not (isinstance(spatial_bounds, list) and len(spatial_bounds) == 4):
            raise ValueError("Spatial bounds must be a list of four elements.")
        self.spatial_bounds = spatial_bounds

    def _tmp_vminmax(self, path_to_data, vlimits_override=None):
        '''
        Note that vmin and vmax would be different for each quantity that you wish to plot, that's why this is a tmp variable.
        Also note that we get these values from the middle frame of the movie
        '''
        if vlimits_override is not None:
            self.vmin = vlimits_override[0]
            self.vmax = vlimits_override[1]
            return self.vmin, self.vmax
        
        parent_dir = Path(path_to_data).resolve()
        frames = sorted(list(parent_dir.glob('*.h5')))
        if not frames:
            print("No .h5 files found in the directory.")
            raise ValueError("No .h5 files found in {}.".format(parent_dir))

        data_middle = osh5io.read_h5(str(frames[len(frames)//2]))
        vmin = np.min(data_middle)
        vmax = np.max(data_middle)
        self.vmin = vmin
        self.vmax = vmax
        return self.vmin, self.vmax

    def _clear_terminal(self):
        """Clear the terminal screen"""
        os.system('clear' if os.name == 'posix' else 'cls') 

    def _look_through_root(self):
        diagnostics = []
        for item in self.root_dir.rglob('*.h5'):
            parent_dir = item.parent.relative_to(self.root_dir)
            if parent_dir not in diagnostics:
                diagnostics.append(parent_dir)

        if not diagnostics:
            print("No subdirectories found.")
            return

        return diagnostics

    def _frame_generator(self, path_to_frame):
        plt.clf()
        data = osh5io.read_h5(path_to_frame)

        if len(np.shape(data)) == 1:
            osh5vis.osplot(data[self.spatial_bounds[0]:self.spatial_bounds[1]], ylim=[self.vmin, self.vmax])
        else:
            osh5vis.osplot(data[self.spatial_bounds[0]:self.spatial_bounds[1], self.spatial_bounds[2]:self.spatial_bounds[3]], vmax=self.vmax, vmin=self.vmin)

        if self.gyrotime:
            plt.title(f"{data.run_attrs['NAME']} {np.round(data.run_attrs['TIME'][0]/self.gyrotime, 2)}" + r" $\omega_{ci}$")

        plt.savefig(f'tmp/{path_to_frame.split("-")[-1]}.png', dpi=self.dpi)

    def _save_movie(self, path_to_tmp, fps=40, x=1920, y=1080, output_name="output"):
        path_to_tmp = Path(path_to_tmp).resolve()
        png_pattern = str(path_to_tmp / '*.h5.png')
        output_file = str(path_to_tmp / f"../{output_name}.mp4")
        # I don't really understand how this works, but it really works
        subprocess.call([
            "ffmpeg", "-framerate", str(fps), "-pattern_type", "glob", "-i", png_pattern,
            "-c:v", "libx264", "-vf", f"scale={x}:{y},format=yuv420p", output_file
        ])


if __name__ == "__main__":
    # Main execution block
    parser = argparse.ArgumentParser(description="Run simplified MagShockZ analysis and generate OSIRIS input file.")
    parser.add_argument('-d', '--data_path', type=str, default=None, help="Path to OSIRIS MS directory")
    parser.add_argument('-g', '--gyrotime', type=float, default=None, help="Gyrofrequency time in OSIRIS units")
    parser.add_argument('-f', '--fps', type=int, default=40, help="Frames per second for the output movie")

    args = parser.parse_args()
    if not args.data_path:
        args.data_path = input("Enter the path to the OSIRIS MS directory: ")
    cli = CLI_MovieMaker(root_dir=args.data_path)
    cli._set_gyrotime(parser.parse_args().gyrotime)
    while True:
        subdirs = cli._look_through_root()
        if not subdirs:
            break
        cli._clear_terminal()
        print(Path(args.data_path).absolute())
        for i in range(len(subdirs)):
            print(f"{i:02d}:    {subdirs[i]}")
        
        user_input = input("\nEnter the number of the subdirectory to animate (or 'exit' to quit): ").strip()
        
        if user_input.lower() == 'exit':
            print("Exiting...")
            break
        
        try:
            # Detect up arrow key (ANSI escape sequence '\x1b[A')
            if user_input == '\x1b[A':
                choice = previous
            else:
                choice = int(user_input)
            if 0 <= choice < len(subdirs):
                previous = choice
                print(f"You selected: {subdirs[choice]}")
                print("full path to data:", cli.root_dir / subdirs[choice])

                choice_dir = Path(cli.root_dir / subdirs[choice]).resolve()
                frames = sorted(list(choice_dir.glob('*.h5')))
                n_jobs = cpu_count()
                
                cli._tmp_vminmax(choice_dir)
                cli._set_dpi(100)
                cli._set_spatial_bounds([0, -1, 0, -1])

                print(f"Number of frames: {len(frames)}")
                print(f"DPI: {cli.dpi}")
                print(f"vmin: {cli.vmin}, vmax: {cli.vmax} \n")
                override = input("To override defaults press any key (or press Enter to use defaults): ").strip()
                if override:
                    vlimits_override = input("Enter vmin and vmax separated by space (e.g., '0.1 0.9'): ").strip()
                    try:
                        vlimits_override = list(map(float, vlimits_override.split()))
                        cli._tmp_vminmax(choice_dir, vlimits_override=vlimits_override)
                    except:
                        print("Invalid input. Using default vmin and vmax.")
                        cli._tmp_vminmax(choice_dir)

                    dpi_override = input("Enter DPI: ").strip()
                    try:
                        cli._set_dpi(int(dpi_override))
                    except:
                        print("Invalid input. Using default DPI of 100.")
                        cli._set_dpi(100)

                    spatial_bounds_override = input("Enter spatial bounds as 'idx_min idx_max idy_min idy_max' (or press Enter to skip): ").strip()
                    try:
                        bounds = list(map(int, spatial_bounds_override.split()))
                        cli._set_spatial_bounds(bounds)
                    except:
                        print(f"Invalid input for spatial bounds. Using default bounds.")
                        cli._set_spatial_bounds([0, -1, 0, -1])

                print("\nWriting files...")
                Path('tmp').mkdir(exist_ok=True)
                if any(Path('tmp').iterdir()):
                    print("There exists a non-empty 'tmp' directory. Exiting to prevent accidental deletion of data.")
                    exit(1)
                # Run that ish in parallel so it goes FAST
                with Pool(n_jobs) as pool:
                    results = pool.map(cli._frame_generator, [str(frame) for frame in frames])

                print("Frames generated and saved as PNG files in 'tmp' directory.")

                cli._save_movie(path_to_tmp='tmp', output_name=str(subdirs[choice]).replace('/', '_'), fps=args.fps)
                if Path('tmp').exists():
                    for filename in os.listdir(Path('tmp')):
                        file_path = os.path.join(Path('tmp'), filename)
                        try:
                            if os.path.isfile(file_path) or os.path.islink(file_path):
                                os.unlink(file_path)
                        except Exception as e:
                            print('Failed to delete %s. Reason: %s' % (file_path, e))
                    os.rmdir(Path('tmp'))

            else:
                print(f"Invalid selection. Please enter a number between 0 and {len(subdirs)-1}.")
                from time import sleep
                sleep(2)
        except ValueError:
            print("Please enter a valid number or 'exit' to quit.")

