"""
Data Subsystem for Fed-LCCF Recommendation System.
Provides dataset preprocessing, SQLite partitioning, and client data loading.
"""

from .client_data_loader import ClientDataLoader

__all__ = ["ClientDataLoader"]
