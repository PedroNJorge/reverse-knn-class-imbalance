#!/bin/bash

# Count lines in all files in current directory
for file in *; do
    if [ -f "$file" ]; then
        echo "$(wc -l < "$file") $file"
    fi
done
