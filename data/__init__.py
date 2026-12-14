"""
Data Subsystem for Fed-LCCF Recommendation System.
Provides dataset preprocessing, SQLite partitioning, and client data loading.
"""

try:
    from .client_data_loader import ClientDataLoader
except ModuleNotFoundError:
    ClientDataLoader = None

__all__ = ["ClientDataLoader"]
