# view tables from s3 without going to download and preview ur csv file
import sys
import pandas as pd

def main():
    if len(sys.argv) < 2:
        print("Usage: python preview_csv.py <csv_path> [n_rows] [aws_profile]")
        sys.exit(1)
    csv_path = sys.argv[1]
    n_rows = 10
    aws_profile = None
    if len(sys.argv) > 2:
        if sys.argv[2].isdigit():
            n_rows = int(sys.argv[2])
            if len(sys.argv) > 3:
                aws_profile = sys.argv[3]
        else:
            aws_profile = sys.argv[2]
    try:
        if csv_path.startswith('s3://'):
            import boto3
            import io
            if aws_profile:
                session = boto3.Session(profile_name=aws_profile)
                s3 = session.client('s3')
            else:
                s3 = boto3.client('s3')
            bucket, key = csv_path.replace('s3://', '').split('/', 1)
            obj = s3.get_object(Bucket=bucket, Key=key)
            df = pd.read_csv(io.BytesIO(obj['Body'].read()))
        else:
            df = pd.read_csv(csv_path)
        # Try to use rich for pretty output
        try:
            from rich.console import Console
            from rich.table import Table
            console = Console()
            table = Table(show_header=True, header_style="bold magenta")
            for col in df.columns:
                table.add_column(str(col), overflow="fold")
            for row in df.head(n_rows).itertuples(index=False):
                table.add_row(*[str(x) for x in row])
            console.print(table)
        except ImportError:
            try:
                from tabulate import tabulate
                print("[INFO] For even prettier tables, install rich: pip install rich")
                print(tabulate(df.head(n_rows), headers='keys', tablefmt='psql', showindex=False))
            except ImportError:
                print("[INFO] For prettier tables, install tabulate: pip install tabulate")
                print(df.head(n_rows).to_string(index=False))
    except Exception as e:
        print(f"Error reading {csv_path}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

# To install rich: pip install rich
# To install tabulate: pip install tabulate
# Example:
#  export AWS_PROFILE=ali-individual-profile &&  python3 preview_csv.py  s3://jimmy-mlops-demo-bucket-001/data/raw/train.csv ali-individual-profile