# 0. Terminal and Linux essentials

The shell is a text interface for working with files and running commands on Linux. Practice locally in a Linux shell (for example, WSL on Windows) before connecting to a shared HPC login node.

## Navigate and inspect

![Illustrative Linux terminal showing pwd, mkdir, cd and ls](../assets/terminal/session.png)

*Illustrative shell session: practice navigation in your own working directory.*

![Root to home to project scripts directory path](../assets/terminal/paths.png)

*Absolute and relative paths identify locations in the filesystem.*

```bash
pwd                    # current working directory
ls -lah                # filenames, including hidden files
cd ~/                   # home directory
cd ..                   # parent directory
```

Commands and paths are case-sensitive on Linux. Use quotes for paths containing spaces. `~` denotes your home directory; `.` denotes the current directory.

## Practice with files

```bash
mkdir -p ~/hpc-practice
cd ~/hpc-practice
printf 'Hello, HPC!\n' > notes.txt
cat notes.txt
head -n 1 notes.txt
cp notes.txt backup.txt
mv backup.txt notes-copy.txt
ls -lh
```

`less` opens text or log files for scrolling (`q` to exit). Tab completes names, the up arrow recalls commands, and Ctrl+C interrupts the current foreground command. Use `rm -i filename` only after inspecting the exact target; deletion is generally permanent. Avoid recursive deletion until you understand its scope.

## Run a program

```bash
python --version
python -c 'print("Hello, HPC!")'
```

Run shell scripts with `bash path/to/script.sh`, or mark a trusted script executable with `chmod u+x script.sh`. On shared clusters, submit computationally intensive commands through the scheduler rather than running them on login nodes.

Next: [HPC fundamentals](01-hpc.md).
