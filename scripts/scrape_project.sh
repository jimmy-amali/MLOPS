#!/bin/bash
# Go to the workspace root (directory containing this script)
cd "$(dirname "$0")/.."

# Output file
OUTFILE="workspace_structure.txt"
> "$OUTFILE"

# Patterns to exclude (directories and files)
EXCLUDE_DIRS="(__pycache__|\.git|\.ipynb_checkpoints|logs?|img|data|models|mlruns|plugins|documentation|init-postgres\.sh|__pycache__|\.DS_Store)"
EXCLUDE_FILES="(\.pyc$|\.pkl$|\.log$|\.png$|\.jpg$|\.jpeg$|\.ico$|\.pdf$|\.zip$|\.tar$|\.gz$|\.db$|\.sqlite$|\.so$|\.a$|\.o$|\.out$|\.bin$|\.exe$|\.swp$|\.bak$|\.tmp$|\.lock$|\.md$|\.txt$)"

# Only include these file extensions (add or remove as needed)
INCLUDE_EXTENSIONS="\.(py|sh|yaml|yml|json|Dockerfile|docker-compose\.yaml|requirements\.txt|conf|cfg|ini|env|sample|example)$"

# Recursively process each directory, skipping excluded ones
find . -type d | grep -Ev "$EXCLUDE_DIRS" | while read -r dir; do
    # List files in the directory, filter by include/exclude patterns
    files=$(find "$dir" -maxdepth 1 -type f | grep -Ev "$EXCLUDE_FILES" | grep -E "$INCLUDE_EXTENSIONS" || true)
    if [ -n "$files" ]; then
        echo "## Directory: $dir" >> "$OUTFILE"
        echo "Contents:" >> "$OUTFILE"
        ls -l $files 2>/dev/null >> "$OUTFILE"
        echo "" >> "$OUTFILE"
        for file in $files; do
            echo "### File: $file" >> "$OUTFILE"
            if file "$file" | grep -q 'text'; then
                echo '```' >> "$OUTFILE"
                # Print file contents, omitting lines that start with #
                grep -v '^#' "$file" >> "$OUTFILE"
                echo '```' >> "$OUTFILE"
            else
                echo "[Non-text or binary file, skipped]" >> "$OUTFILE"
            fi
            echo "" >> "$OUTFILE"
        done
        echo "" >> "$OUTFILE"
    fi
done

echo "Workspace structure (important code/config files only, docs/comments removed) has been logged in $OUTFILE" 