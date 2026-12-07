# Automated Data Cleaning & Anomaly Detection

A machine learning-powered pipeline that automates data cleaning, intelligently fills missing values with **Random Forest**, and identifies unusual records using **Isolation Forest**, helping turn raw data into analysis-ready datasets.

## Login, free trial and payments

The app signs users in with Google, gives each account one free run, and sells
extra runs through Paystack. See [SETUP.md](SETUP.md) for the accounts and
environment variables needed, and what is protected. Run the tests with:

    TEST_DATABASE_URL=postgresql://... python -m pytest tests

(`TEST_DATABASE_URL` must point to a PostgreSQL database with `db/schema.sql` applied.)
