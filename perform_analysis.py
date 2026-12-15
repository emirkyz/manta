from pathlib import Path
import manta


def mock_db_test():
    global output_dir, file_path
    # Get data from PostgreSQL database and convert to CSV
    import os

    import pandas as pd
    import psycopg2

    # Database connection parameters
    db_config = {
        "host": "localhost",
        "database": "turkcell",
        "user": "emir_dxhub",
        "password": "123",
        "port": 5432,
    }

    # SQL query to fetch data
    sql_query = """select distinct rev_submit_millis_since_epoch, device, review_text
                   from dxhub.playstore_app_reviews
                   where package_name = 'com.turkcell.ott'
                     and reviewer_language = 'tr'
                   order by rev_submit_millis_since_epoch desc"""

    try:
        # Connect to PostgreSQL database
        print("Connecting to PostgreSQL database...")
        conn = psycopg2.connect(**db_config)

        # Execute query and load into DataFrame
        print("Executing SQL query...")
        df = pd.read_sql_query(sql_query, conn)

        # Close database connection
        conn.close()
        print(f"Successfully fetched {len(df)} records from database")

        # Create output directory if it doesn't exist
        output_dir = "datasets"
        os.makedirs(output_dir, exist_ok=True)

        # Save to CSV
        csv_file_path = os.path.join(output_dir, "database_export.csv")
        df.to_csv(csv_file_path, index=False, sep="|", encoding="utf-8")
        print(f"Data exported to: {csv_file_path}")

        # Update file_path to use the exported CSV
        file_path = csv_file_path

    except psycopg2.Error as e:
        print(f"Database error: {e}")
        print("Falling back to original CSV file...")
        file_path = "datasets/playstore.csv"
    except Exception as e:
        print(f"Error: {e}")
        print("Falling back to original CSV file...")
        file_path = "datasets/playstore.csv"


def get_df_from_db(db_path: Path, table_name: str):
    """Load df from SQLite database."""
    import pandas as pd

    connection_path = str(db_path)
    import sqlite3

    conn = sqlite3.connect(connection_path)
    df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    conn.close()
    return df


if __name__ == "__main__":
    # file_path = "tools/misc/DNA/combined_dna_sequence.csv"
    file_path = "datasets/abstracts_pubmed_v2.csv"
    file_path = "datasets/radiology_imaging.csv"
    # file_path = "../pubmed_articles.csv"
    file_path = "custom_datasets/radiology_imaging_articles_paper.csv"
    file_path = "custom_datasets/beyza_hoca_veri.csv"
    file_path = "citiation_rank/heart_failure_with_pagerank.csv"
    column = "abstract"

    # N-gram Discovery via BPE:
    # The n_grams_to_discover parameter enables BPE-based n-gram discovery for English text.
    # It specifies how many additional multi-word tokens (n-grams) to discover.
    # For example, n_grams_to_discover=300 will discover 300 new word combinations
    # like "machine_learning", "deep_learning", etc. that frequently appear together.
    # This expands the vocabulary to capture meaningful phrases, improving topic quality.
    result = manta.run_topic_analysis(
        # filepath=file_path,
        dataframe=get_df_from_db(
            Path(
                "/Users/emirkarayagiz/Work/nmf-standalone/custom_datasets/beyza_hoca_yeni.db"
            ),
            "articles",
        ),
        column="AB",
        separator=",",
        language="EN",
        lemmatize=True,
        topic_count=15,
        words_per_topic=30,
        nmf_method="pnmf",  # "nmf" or "nmtf" or "pnmf"
        tokenizer_type="bpe",
        filter_app=False,
        data_filter_options={
            "filter_app_country": "TR",
            "filter_app_country_column": "reviewer_language",
            "filter_app_name": "com.turkcell.ott",
            "filter_app_column": "package_name",
        },
        emoji_map=False,
        n_grams_to_discover=300,  # or an integer like 200, or None to disable
        generate_wordclouds=True,
        save_to_db=False,
        word_pairs_out=False,
        topic_distribution=True,
        export_excel=False,
        pagerank_column="pagerank",
        output_dir="results/beyza_hoca_yeni_veri",
        gen_tsne=True,
        # journal/affiliation distribution analysis
        journal_column="JT",
        affiliation_column="AD",
    )
