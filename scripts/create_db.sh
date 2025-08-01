#!/bin/bash

set -e
# Exit immediately if any command returns a non-zero status (fail).

set -u
# Treat usage of unset variables as an error and exit immediately.

# Define a function to create a PostgreSQL database if it doesn't already exist
function create_database() {
    local database=$1  # Get the database name from the first argument
    echo "  Creating database '$database' if it does not exist"

    # Check if the database already exists using SQL query
    # -v ON_ERROR_STOP=1 makes psql exit on SQL errors
    # -tc: -t removes headers/footers, -c executes the command
    # If "SELECT 1" returns nothing, create the database
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" -tc "SELECT 1 FROM pg_database WHERE datname = '$database'" | grep -q 1 || \
        psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" -c "CREATE DATABASE \"$database\";"

    # Grant all privileges on the created database to the PostgreSQL user
    psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" -c "GRANT ALL PRIVILEGES ON DATABASE \"$database\" TO \"$POSTGRES_USER\";"
}

# Check if the environment variable POSTGRES_MULTIPLE_DATABASES is set and not empty
if [ -n "${POSTGRES_MULTIPLE_DATABASES:-}" ]; then
    echo "Multiple database creation requested: $POSTGRES_MULTIPLE_DATABASES"

    # Convert comma-separated list into space-separated and loop through each
    for db in $(echo $POSTGRES_MULTIPLE_DATABASES | tr ',' ' '); do
        create_database $db  # Call the function to create each database
    done

    echo "Multiple databases created"
fi
