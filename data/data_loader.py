"""
Data Loading Utilities for MarketingAgent

Handles downloading and preparing the UCI Online Retail II and IBM Telco Churn datasets.
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
import zipfile
import logging
from sqlalchemy import create_engine

import config

logger = logging.getLogger(__name__)


class DataLoader:
    """Utility class for loading and preparing datasets"""

    # Dataset URLs
    UCI_RETAIL_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx"
    TELCO_CHURN_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or config.DATA_DIR
        self.data_dir.mkdir(exist_ok=True)

    def download_file(self, url: str, filename: str) -> Path:
        """Download a file from URL"""
        filepath = self.data_dir / filename

        if filepath.exists():
            logger.info(f"File {filename} already exists, skipping download")
            return filepath

        logger.info(f"Downloading {filename} from {url}")
        urllib.request.urlretrieve(url, filepath)
        logger.info(f"Downloaded {filename}")

        return filepath

    def load_uci_retail(self, force_download: bool = False) -> pd.DataFrame:
        """
        Load the UCI Online Retail II dataset.

        The dataset contains transactions from a UK-based online retailer
        from Dec 2009 to Dec 2011.

        Returns:
            DataFrame with columns: Invoice, StockCode, Description, Quantity,
            InvoiceDate, Price, CustomerID, Country
        """
        filename = "online_retail_II.xlsx"
        filepath = self.data_dir / filename

        if not filepath.exists() or force_download:
            self.download_file(self.UCI_RETAIL_URL, filename)

        logger.info("Loading UCI Online Retail II dataset...")

        # Load both sheets (2009-2010 and 2010-2011)
        df_2009 = pd.read_excel(filepath, sheet_name='Year 2009-2010')
        df_2010 = pd.read_excel(filepath, sheet_name='Year 2010-2011')

        df = pd.concat([df_2009, df_2010], ignore_index=True)

        # Clean data
        df = self._clean_retail_data(df)

        logger.info(f"Loaded {len(df)} retail transactions")
        return df

    def _clean_retail_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the retail dataset"""

        # Remove rows with missing CustomerID
        df = df.dropna(subset=['Customer ID'])

        # Convert CustomerID to string
        df['Customer ID'] = df['Customer ID'].astype(int).astype(str)

        # Rename columns for consistency
        df = df.rename(columns={
            'Customer ID': 'CustomerID',
            'Invoice': 'InvoiceNo'
        })

        # Remove cancelled orders (starting with 'C')
        df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

        # Remove negative quantities and prices
        df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]

        # Calculate total amount per line
        df['TotalAmount'] = df['Quantity'] * df['Price']

        # Ensure InvoiceDate is datetime
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

        return df

    def load_telco_churn(self, force_download: bool = False) -> pd.DataFrame:
        """
        Load the IBM Telco Customer Churn dataset.

        The dataset contains customer information for a telecom company
        with churn labels.

        Returns:
            DataFrame with customer demographics, services, and churn status
        """
        filename = "Telco-Customer-Churn.csv"
        filepath = self.data_dir / filename

        if not filepath.exists() or force_download:
            self.download_file(self.TELCO_CHURN_URL, filename)

        logger.info("Loading IBM Telco Churn dataset...")
        df = pd.read_csv(filepath)

        # Clean data
        df = self._clean_telco_data(df)

        logger.info(f"Loaded {len(df)} telco customers")
        return df

    def _clean_telco_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the telco dataset"""

        # Handle TotalCharges (has spaces for new customers)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = df['TotalCharges'].fillna(0)

        # Convert SeniorCitizen to Yes/No for consistency
        df['SeniorCitizen'] = df['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

        return df

    def load_to_database(
        self,
        retail_df: pd.DataFrame = None,
        telco_df: pd.DataFrame = None,
        database_url: str = None
    ):
        """
        Load datasets into SQLite database for SQL querying.

        Args:
            retail_df: Retail transaction data
            telco_df: Telco customer data
            database_url: Database URL (default: config.DATABASE_URL)
        """
        database_url = database_url or config.DATABASE_URL
        engine = create_engine(database_url)

        if retail_df is not None:
            logger.info("Loading retail data to database...")

            # Create transactions table
            retail_df.to_sql('transactions', engine, if_exists='replace', index=False)

            # Create aggregated customer table
            customer_agg = retail_df.groupby('CustomerID').agg({
                'InvoiceNo': 'nunique',
                'TotalAmount': 'sum',
                'InvoiceDate': ['min', 'max'],
                'Quantity': 'sum',
                'Country': 'first'
            })
            customer_agg.columns = [
                'total_orders', 'total_revenue', 'first_purchase',
                'last_purchase', 'total_items', 'country'
            ]
            customer_agg = customer_agg.reset_index()
            customer_agg.to_sql('customers_retail', engine, if_exists='replace', index=False)

            logger.info("Retail data loaded to database")

        if telco_df is not None:
            logger.info("Loading telco data to database...")
            telco_df.to_sql('customers_telco', engine, if_exists='replace', index=False)
            logger.info("Telco data loaded to database")

    def get_sample_data(self, dataset: str = 'retail', n_rows: int = 1000) -> pd.DataFrame:
        """Get a sample of data for testing"""

        if dataset == 'retail':
            df = self.load_uci_retail()
            return df.sample(n=min(n_rows, len(df)), random_state=42)
        elif dataset == 'telco':
            df = self.load_telco_churn()
            return df.sample(n=min(n_rows, len(df)), random_state=42)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")


def prepare_datasets():
    """Download and prepare all datasets"""
    loader = DataLoader()

    print("Preparing datasets...")

    # Load datasets
    print("\n1. Loading UCI Online Retail II dataset...")
    retail_df = loader.load_uci_retail()
    print(f"   - {len(retail_df)} transactions")
    print(f"   - {retail_df['CustomerID'].nunique()} unique customers")
    print(f"   - Date range: {retail_df['InvoiceDate'].min()} to {retail_df['InvoiceDate'].max()}")

    print("\n2. Loading IBM Telco Churn dataset...")
    telco_df = loader.load_telco_churn()
    print(f"   - {len(telco_df)} customers")
    print(f"   - Churn rate: {(telco_df['Churn'] == 'Yes').mean():.1%}")

    print("\n3. Loading data to SQLite database...")
    loader.load_to_database(retail_df, telco_df)

    print("\nDataset preparation complete!")
    print(f"Database location: {config.DATABASE_URL}")

    return retail_df, telco_df


if __name__ == "__main__":
    prepare_datasets()
