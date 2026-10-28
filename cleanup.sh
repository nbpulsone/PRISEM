#!/bin/bash

# copy notes to backup
cp logs/notes/* ../notes_backup/PRISEM/ -r
echo "Notes copied to backup."

# remove log files and allocation output files
rm -rf logs/*.out logs/*.err
rm -f allocation_*.jsonl
echo "Log files and allocation output files removed."