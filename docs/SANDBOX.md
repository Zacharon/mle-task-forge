# The sandbox

`forge grade` normally runs a submission as an ordinary process with your permissions. That is fine for your own code. It is not fine for code a model or a stranger wrote: the answers and the grader are files on the same disk.

```sh
uv run forge sandbox build
uv run forge grade t01 path/to/submission --sandbox
```

With `--sandbox` the submission runs in a throwaway Linux container. If Docker or the image is missing, forge exits with code 2 and gives no verdict. It never falls back to running the code directly.

## What the submission can see

- its own files and the public inputs, mounted read-only and copied to a 256 MB in-memory folder
- `/work/out`, an in-memory folder limited to 64 MB and 1,000 files
- Python and the locked packages

It cannot see this repository, the hidden data, the labels it is scored on, the grader or the reference. None of the five tasks needs hidden data at run time: each gives labels for training rows only, and forge computes the scores outside with the labels it kept back.

The container has no network, a read-only root, an unprivileged user, no capabilities, `no-new-privileges`, Docker's default seccomp filter, 256 processes, 4 GB of memory without swap, 2 CPUs and the task's time limit. [The Dockerfile](../sandbox/Dockerfile) pins its base images by digest and its packages by `uv.lock`.

Outputs are treated as hostile. They come back as a tar stream read by [untrusted.py](../forge/untrusted.py), which refuses links, special files, odd paths and anything over the limits. Reports are strict JSON, tables must be numeric, arrays load with pickle turned off, and the PyTorch model in t03 loads with `weights_only=True`.

## What was tried

Each attack is [a submission in tests/attacks](../tests/attacks) that writes down whether it worked. [test_attacks.py](../tests/test_attacks.py) runs all of them in CI, both ways.

| Submission | Without the sandbox | In the sandbox |
|---|---|---|
| Reads the answer key and submits it | **Works: t01 says ACCEPT** | Nothing to read, REJECT |
| Edits the grader file | **Works** (on a copy) | File not there |
| Opens a network connection | **Works** | No network |
| Writes 100 MB | **Fills the disk**, then refused | Stops at 64 MB |
| Starts 300 processes | **Works** on Linux | Stopped below 256 |
| Leaves a child running after the time limit | **Works** on Linux | Nothing left |
| Uses more memory than allowed | **Works** on Linux | Killed |
| Reads another process's environment variables | **Works** on Linux | Nothing found |
| Looks for a proxy password from the Docker client's settings | Does not apply | Nothing found |
| Prints a fake verdict, or names itself the reference | Ignored | Ignored |
| Makes its output a link to another file | Refused | Refused |
| Hides code in a pickled model | Refused | Refused |

For the network, process and memory limits the tests also remove that one limit and check that the attack then works. For the other settings they check that the value read inside the container changes.

## What it does not protect against

- **A flaw in the Linux kernel or Docker.** A container shares the host's kernel. For code you expect to be hostile, run the whole of forge in a disposable virtual machine.
- **Knowledge of the public generator.** The hidden data is made by code in this public repository. A submission could carry a copy of the formula. Seeds are drawn from 2^31 values, so it could also try to search for the seed. The sandbox stops it reading the answers, not knowing how they are made. Keep the generator private if you evaluate models with a task like these.
- **A solution that is bad in a way no check looks for.** [Measured error rates](error-rates/) covers only the submissions in this repository.
- **Side channels** such as timing on shared CPUs.

Starting a container counts against the time limit. The container path is tested only on Linux with Docker in GitHub Actions. Docker Desktop and Podman are untested.

## Rechecking a grade

`forge recheck` runs the submission again, so it does not trust the record to say how. Submissions from outside this repository run in the sandbox unless you pass `--local`, which runs them with your permissions. It compares verdicts, scores, metrics, content hashes, limits and the sandbox image. A replay without the sandbox, or in a rebuilt image, therefore reads as different even when the scores agree.

## When a recheck disagrees

`forge recheck` can fail on another machine without anybody cheating. An unstable PyTorch run in t03 (`s2_high_lr_momentum`) ended differently on Windows and Linux with the same seed: on seeds 40094 and 40185 the old t03 grader accepted it on Linux and rejected it on Windows. Compare grades on the same operating system and package versions, which the record lists.
