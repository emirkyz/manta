"""Cache management for MANTA preprocessing data."""

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sparse

from .processing_utils import ProcessingPaths, CachedData, ModelComponents
from ..utils.console.console_manager import ConsoleManager

# Chunk size for memory-efficient HDF5 writes
CHUNK_SIZE = 10000


# Version 5: TF-IDF fixes (real term counts, nonnegative Turkish IDF, empty-row handling).
# Version 6: full-precision timestamps; missing journal/affiliation stored as missing.
# Older caches are rejected and rebuilt.
CACHE_FORMAT_VERSION = 6


def _metadata_to_text(value) -> str:
    """Serialize one journal/affiliation value; missing values become "".

    str(np.nan) is "nan", which reloaded as a journal named "nan".
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value)


class CacheManager:
    """Manages loading and saving of preprocessed data and model components.

    This class handles all file I/O for cached TF-IDF matrices, metadata,
    and trained model components. It provides a clean interface to avoid
    repeating complex serialization/deserialization logic.
    """

    @staticmethod
    def load_cached_data(
        paths: ProcessingPaths,
        console: Optional[ConsoleManager] = None
    ) -> CachedData:
        """Load cached preprocessing results from disk.

        Loads the TF-IDF matrix and metadata (vocab, text_array, datetime_series)
        from previously cached files. Supports both new HDF5 format and legacy
        NPZ format for backward compatibility.

        Args:
            paths: ProcessingPaths object with file locations
            console: Optional console manager for status messages

        Returns:
            CachedData object with loaded preprocessing results

        Raises:
            FileNotFoundError: If cache files don't exist
            ValueError: If cache files are corrupted or invalid
        """
        if console:
            console.print_status(
                f"Loading sparse matrix from {paths.tfidf_matrix_file.name}...",
                "processing"
            )

        # Load sparse TF-IDF matrix
        tdm = sparse.load_npz(paths.tfidf_matrix_file)

        # Determine which format to load (HDF5 or legacy NPZ)
        if paths.metadata_file.exists():
            # New HDF5 format
            if console:
                console.print_status(
                    f"Loading metadata from {paths.metadata_file.name} (HDF5 format)...",
                    "processing"
                )
            return CacheManager._load_from_hdf5(paths.metadata_file, tdm, console)

        elif paths.metadata_file_legacy.exists():
            # Legacy NPZ format (backward compatibility)
            if console:
                console.print_status(
                    f"Loading metadata from {paths.metadata_file_legacy.name} (legacy NPZ format)...",
                    "processing"
                )
            return CacheManager._load_from_npz(paths.metadata_file_legacy, tdm, console)

        else:
            raise FileNotFoundError(
                f"No metadata cache found at {paths.metadata_file} or {paths.metadata_file_legacy}"
            )

    @staticmethod
    def save_cached_data(
        paths: ProcessingPaths,
        data: CachedData,
        console: Optional[ConsoleManager] = None
    ) -> None:
        """Save preprocessing results to cache files using HDF5 for memory efficiency.

        Saves the TF-IDF matrix (NPZ) and metadata (HDF5) for future reuse.
        Uses chunked HDF5 writes to reduce memory usage for large datasets.

        Args:
            paths: ProcessingPaths object with file locations
            data: CachedData object to save
            console: Optional console manager for status messages
        """
        if console:
            console.print_status(
                f"Saving sparse TF-IDF matrix to {paths.tfidf_matrix_file.name}...",
                "processing"
            )

        # Save sparse matrix (keep as NPZ - scipy.sparse handles this efficiently)
        sparse.save_npz(paths.tfidf_matrix_file, data.tdm)

        if console:
            console.print_status("TF-IDF matrix saved.", "success")
            console.print_status(
                f"Saving metadata to {paths.metadata_file.name} (HDF5 format)...",
                "processing"
            )

        # Remove old HDF5 file if exists (fresh start)
        if paths.metadata_file.exists():
            paths.metadata_file.unlink()

        # Save metadata using HDF5 with chunked writes for memory efficiency
        CacheManager._save_to_hdf5(paths.metadata_file, data, console)

        if console:
            console.print_status("Metadata saved.", "success")

    @staticmethod
    def _serialize_datetime(datetime_series: pd.Series) -> dict:
        """Convert datetime series to serializable format.

        Expects datetime_series to already be converted to datetime64 dtype
        (handled upstream by DatetimeDetector.convert_to_datetime).

        Args:
            datetime_series: Pandas Series with datetime values

        Returns:
            Dictionary with 'year' and 'month' NumPy arrays
        """
        # Fallback conversion if not already datetime (e.g. legacy code paths)
        if not pd.api.types.is_datetime64_any_dtype(datetime_series):
            from manta.utils.datetime_handler import DatetimeDetector
            fmt = DatetimeDetector.infer_format(datetime_series)
            datetime_series = DatetimeDetector.convert_to_datetime(datetime_series, fmt)

        # Store full-precision timestamps as int64 nanoseconds. NaT becomes
        # the int64 minimum and reloads as NaT. Year and month alone lost the
        # day, so every date reloaded as the 1st of its month.
        values = pd.Series(datetime_series)
        if getattr(values.dt, 'tz', None) is not None:
            values = values.dt.tz_convert(None)
        return {'ns': values.to_numpy(dtype='datetime64[ns]').view('int64')}

    @staticmethod
    def _deserialize_datetime(datetime_data) -> pd.Series:
        """Convert serialized datetime data back to pandas Series.

        Handles both new format (dict with year/month) and legacy formats
        (year values or POSIX timestamps) for backward compatibility.

        Args:
            datetime_data: Either a dict with 'year'/'month' keys or a NumPy array

        Returns:
            Pandas Series with properly typed datetime values
        """
        # Current format: int64 nanoseconds, NaT stored as the int64 minimum
        if hasattr(datetime_data, 'keys') and 'ns' in datetime_data:
            ns = np.asarray(datetime_data['ns'], dtype='int64')
            return pd.Series(ns.view('datetime64[ns]'))

        # Older format: dictionary with year and month arrays
        if isinstance(datetime_data, dict) or (hasattr(datetime_data, 'keys') and 'year' in datetime_data):
            year = datetime_data['year']
            month = datetime_data['month']

            # Create DataFrame with year, month, and day=1
            datetime_df = pd.DataFrame({
                'year': year,
                'month': month,
                'day': 1
            })

            # Convert to datetime
            return pd.to_datetime(datetime_df)

        # Legacy format: NumPy array (backward compatibility)
        datetime_array = datetime_data
        datetime_series = pd.Series(datetime_array)

        # Check if values are years (between 1900-2100)
        if datetime_series.min() > 1900 and datetime_series.max() < 2100:
            # These are year values - convert to datetime
            year_strings = datetime_series.astype(int).astype(str)
            return pd.to_datetime(year_strings, format='%Y')

        # Check if values are POSIX timestamps (> 1 billion = after 2001)
        elif datetime_series.min() > 1e9:
            # These are POSIX timestamps - convert with unit='s'
            return pd.to_datetime(datetime_series, unit='s')

        # Return as-is if neither pattern matches
        return datetime_series

    # ========== HDF5 Save/Load Methods ==========

    @staticmethod
    def _save_to_hdf5(
        path: Path,
        data: CachedData,
        console: Optional[ConsoleManager] = None
    ) -> None:
        """Save metadata to HDF5 file with chunked writing for memory efficiency.

        Uses chunked writes for large arrays (especially text_array) to avoid
        loading everything into memory at once.

        Args:
            path: Path to HDF5 file
            data: CachedData object to save
            console: Optional console manager for status messages
        """
        # Variable-length string type for vocab and documents
        dt = h5py.special_dtype(vlen=str)

        with h5py.File(str(path), 'w') as f:
            # Save vocab (usually smaller, single write is fine)
            f.create_dataset('vocab', data=data.vocab, dtype=dt, compression='gzip')
            # TODO: Might change back. check results
            # Save preprocessed documents with chunked writing (key memory optimization)
            n_docs = len(data.text_array)
            chunk_size = min(CHUNK_SIZE, n_docs) if n_docs > 0 else 1
            docs_ds = f.create_dataset(
                'documents',
                shape=(n_docs,),
                dtype=dt,
                chunks=(chunk_size,),
                compression='gzip'
            )

            # Write documents in chunks to avoid memory spike
            for start in range(0, n_docs, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, n_docs)
                docs_ds[start:end] = data.text_array[start:end]


            if data.original_text_array is not None:
                # Save original documents with chunked writing
                n_orig_docs = len(data.original_text_array)
                orig_docs_ds = f.create_dataset(
                    'original_documents',
                    shape=(n_orig_docs,),
                    dtype=dt,
                    chunks=(chunk_size,),
                    compression='gzip'
                )

                # Write original documents in chunks
                for start in range(0, n_orig_docs, CHUNK_SIZE):
                    end = min(start + CHUNK_SIZE, n_orig_docs)
                    orig_docs_ds[start:end] = data.original_text_array[start:end]

            # Save datetime arrays if present
            if data.datetime_series is not None:
                datetime_dict = CacheManager._serialize_datetime(data.datetime_series)
                dt_grp = f.create_group('datetime')
                dt_grp.create_dataset('ns', data=datetime_dict['ns'], compression='gzip')

            # Save pagerank weights if present
            if data.pagerank_weights is not None and len(data.pagerank_weights) > 0:
                f.create_dataset(
                    'pagerank_weights',
                    data=data.pagerank_weights,
                    compression='gzip'
                )

            # Save journal series if present
            if data.journal_series is not None and len(data.journal_series) > 0:
                journal_values = [_metadata_to_text(v) for v in data.journal_series]
                f.create_dataset('journal_series', data=journal_values, dtype=dt, compression='gzip')

            # Save affiliation series if present
            if data.affiliation_series is not None and len(data.affiliation_series) > 0:
                affil_values = [_metadata_to_text(v) for v in data.affiliation_series]
                f.create_dataset('affiliation_series', data=affil_values, dtype=dt, compression='gzip')

            # Save metadata scalars as attributes
            meta_grp = f.create_group('metadata')
            meta_grp.attrs['datetime_is_combined'] = data.datetime_is_combined
            meta_grp.attrs['format_version'] = CACHE_FORMAT_VERSION

    @staticmethod
    def _load_from_hdf5(
        path: Path,
        tdm: sparse.csr_matrix,
        console: Optional[ConsoleManager] = None
    ) -> CachedData:
        """Load metadata from HDF5 file.

        Args:
            path: Path to HDF5 file
            tdm: Pre-loaded sparse TF-IDF matrix
            console: Optional console manager for status messages

        Returns:
            CachedData object with loaded preprocessing results
        """
        with h5py.File(str(path), 'r') as f:
            # Check format version and warn if outdated
            saved_version = f['metadata'].attrs.get('format_version', 1) if 'metadata' in f else 1
            if saved_version < CACHE_FORMAT_VERSION:
                raise ValueError(
                    f"Cache format version {saved_version} was written with an older TF-IDF weighting or lossy metadata "
                    f"(current version {CACHE_FORMAT_VERSION}). Reprocessing required."
                )

            # Load vocab
            vocab = [v.decode('utf-8') if isinstance(v, bytes) else v for v in f['vocab'][:]]

            # Load preprocessed documents
            text_array = [d.decode('utf-8') if isinstance(d, bytes) else d for d in f['documents'][:]]

            # Load original documents (backward compatibility: fallback to preprocessed if missing)
            if 'original_documents' in f:
                original_text_array = [d.decode('utf-8') if isinstance(d, bytes) else d for d in f['original_documents'][:]]
            else:
                # Old cache format without original text - force reprocessing by raising error
                if console:
                    console.print_warning(
                        "Cache format is outdated (missing original_documents). Reprocessing required.",
                        tag="CACHE"
                    )
                raise ValueError(
                    "Cache file is missing 'original_documents' field. "
                    "Please delete cache and reprocess to use original text in outputs."
                )

            # Load datetime if present
            datetime_series = None
            datetime_is_combined = False
            if 'datetime' in f:
                datetime_series = CacheManager._deserialize_datetime({'ns': f['datetime/ns'][:]})
                datetime_is_combined = f['metadata'].attrs.get('datetime_is_combined', False)

            # Load pagerank weights if present
            pagerank_weights = None
            if 'pagerank_weights' in f:
                pagerank_weights = f['pagerank_weights'][:]

            # Load journal series if present
            journal_series = None
            if 'journal_series' in f:
                raw = [v.decode('utf-8') if isinstance(v, bytes) else v for v in f['journal_series'][:]]
                journal_series = pd.Series(raw, dtype=object).replace("", np.nan)

            # Load affiliation series if present
            affiliation_series = None
            if 'affiliation_series' in f:
                raw = [v.decode('utf-8') if isinstance(v, bytes) else v for v in f['affiliation_series'][:]]
                affiliation_series = pd.Series(raw, dtype=object).replace("", np.nan)

        if console:
            console.print_status("Loaded pre-processed data (HDF5 format).", "success")

        return CachedData(
            tdm=tdm,
            vocab=vocab,
            text_array=text_array,
            original_text_array=original_text_array,
            datetime_series=datetime_series,
            datetime_is_combined=datetime_is_combined,
            pagerank_weights=pagerank_weights,
            journal_series=journal_series,
            affiliation_series=affiliation_series
        )

    @staticmethod
    def _load_from_npz(
        path: Path,
        tdm: sparse.csr_matrix,
        console: Optional[ConsoleManager] = None
    ) -> CachedData:
        """Load metadata from legacy NPZ file (backward compatibility).

        Args:
            path: Path to NPZ file
            tdm: Pre-loaded sparse TF-IDF matrix
            console: Optional console manager for status messages

        Returns:
            CachedData object with loaded preprocessing results
        """
        with np.load(path, allow_pickle=True) as file:
            vocab = list(file["vocab"])
            text_array = list(file["text_array"])

            # Load original text array (legacy NPZ won't have it - force reprocessing)
            if console:
                console.print_warning(
                    "Legacy NPZ cache format detected (missing original text). Reprocessing required.",
                    tag="CACHE"
                )
            raise ValueError(
                "Legacy NPZ cache format does not contain original_documents. "
                "Please delete cache and reprocess to use original text in outputs."
            )

            # Note: The code below is unreachable but kept for reference
            # Handle datetime series if present
            datetime_series = None
            datetime_is_combined = False

            # Try new format first (year and month arrays)
            if "datetime_year" in file and "datetime_month" in file:
                datetime_dict = {
                    'year': file["datetime_year"],
                    'month': file["datetime_month"]
                }
                datetime_series = CacheManager._deserialize_datetime(datetime_dict)
                datetime_is_combined = bool(file["datetime_is_combined"]) if "datetime_is_combined" in file else True

            # Fall back to legacy format for backward compatibility
            elif "datetime_series" in file and file["datetime_series"] is not None:
                datetime_series = CacheManager._deserialize_datetime(file["datetime_series"])
                datetime_is_combined = False

            # Load PageRank weights if present
            pagerank_weights = None
            if "pagerank_weights" in file:
                pr_weights = file["pagerank_weights"]
                if pr_weights is not None and len(pr_weights) > 0:
                    pagerank_weights = pr_weights

        if console:
            console.print_status("Loaded pre-processed data (legacy NPZ format).", "success")

        return CachedData(
            tdm=tdm,
            vocab=vocab,
            text_array=text_array,
            original_text_array=text_array,  # Fallback to preprocessed text
            datetime_series=datetime_series,
            datetime_is_combined=datetime_is_combined,
            pagerank_weights=pagerank_weights
        )

    @staticmethod
    def save_model_components(
        paths: ProcessingPaths,
        components: ModelComponents,
        variant_table_name: Optional[str] = None,
        console: Optional[ConsoleManager] = None
    ) -> None:
        """Save trained model components to disk.

        Args:
            paths: ProcessingPaths object with file locations
            components: ModelComponents object with W, H, vocab, etc.
            variant_table_name: Optional variant name for NMF-specific models
            console: Optional console manager for status messages

        Raises:
            IOError: If unable to write to disk
        """
        if console:
            console.print_status("Saving model components...", "processing")

        # Get the appropriate model file path
        model_file = paths.model_file(variant_table_name)

        # Ensure the output directory exists
        model_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Save all components
            np.savez_compressed(model_file, **components.to_dict())

            if console:
                console.print_status(
                    f"Model components saved to {model_file.name}",
                    "success"
                )

        except Exception as e:
            if console:
                console.print_status(
                    f"Warning: Failed to save model components: {e}",
                    "warning"
                )
            raise

    @staticmethod
    def load_model_components(
        paths: ProcessingPaths,
        variant_table_name: Optional[str] = None,
        console: Optional[ConsoleManager] = None
    ) -> ModelComponents:
        """Load trained model components from disk.

        Args:
            paths: ProcessingPaths object with file locations
            variant_table_name: Optional variant name for NMF-specific models
            console: Optional console manager for status messages

        Returns:
            ModelComponents object with loaded W, H, vocab, etc.

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        model_file = paths.model_file(variant_table_name)

        if console:
            console.print_status(
                f"Loading model components from {model_file.name}...",
                "processing"
            )

        with np.load(model_file, allow_pickle=True) as data:
            components = ModelComponents(
                W=data['W'],
                H=data['H'],
                vocab=list(data['vocab']),
                text_array=[],
                S=data['S'] if 'S' in data else None
            )

        if console:
            console.print_status("Model components loaded.", "success")

        return components
