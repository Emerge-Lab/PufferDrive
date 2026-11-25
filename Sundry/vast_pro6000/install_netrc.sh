#!/bin/bash
# Run on the box by push_to_box.sh: makes the netrc block read on stdin the only api.wandb.ai entry in ~/.netrc.
set -euo pipefail
umask 077
touch ~/.netrc
awk '/^machine /{skip = ($2 == "api.wandb.ai")} !skip' ~/.netrc > ~/.netrc.new
cat >> ~/.netrc.new
mv ~/.netrc.new ~/.netrc
grep -q "^machine api.wandb.ai" ~/.netrc
