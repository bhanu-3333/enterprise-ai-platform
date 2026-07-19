import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Optional
from config import DATASETS, logger

@st.cache_data(show_spinner="Loading dataset from disk...")
def _read_csv_file(filepath: Path) -> Optional[pd.DataFrame]:
    """
    Helper function to read a CSV file from disk with Streamlit caching.
    Uses pathlib.Path and standard logging.
    """
    try:
        logger.info(f"Reading CSV dataset from {filepath}")
        try:
            df = pd.read_csv(filepath)
        except UnicodeDecodeError:
            try:
                logger.info(f"Unicode decode failed, retrying with ISO-8859-1 encoding for {filepath}")
                df = pd.read_csv(filepath, encoding="ISO-8859-1")
            except UnicodeDecodeError:
                logger.info(f"Unicode decode failed, retrying with cp1252 encoding for {filepath}")
                df = pd.read_csv(filepath, encoding="cp1252")
        return df
    except Exception as e:
        logger.error(f"Failed to read CSV at {filepath}: {str(e)}")
        raise RuntimeError(f"Error loading file {filepath.name}: {str(e)}") from e

class DatasetLoader:
    """
    Handles data loading logic.
    If the requested dataset is missing from local storage,
    it shows an elegant Streamlit warning and file uploader to allow the user
    to drop the required dataset directly, saving it into the datasets directory.
    """
    @staticmethod
    def load_dataset(key: str) -> Optional[pd.DataFrame]:
        """
        Loads the dataset associated with the key. If missing, renders an upload widget in the UI.
        
        Args:
            key: Unique key matching a dataset configuration in config.py
            
        Returns:
            pd.DataFrame if loaded successfully, else None (stops page rendering).
        """
        try:
            if key not in DATASETS:
                logger.error(f"Invalid dataset key requested: {key}")
                st.error(f"System Error: Dataset key '{key}' is invalid.")
                return None
                
            dataset_info = DATASETS[key]
            filepath: Path = dataset_info["path"]
            filename: str = dataset_info["filename"]
            name: str = dataset_info["name"]
            description: str = dataset_info["description"]
            
            # Check if local file exists on disk
            if filepath.exists() and filepath.is_file():
                return _read_csv_file(filepath)
            
            # If missing, prompt user to upload via Streamlit UI
            logger.warning(f"Dataset '{name}' ({filename}) is missing. Prompting upload.")
            
            st.markdown(
                f"""
                <div class="dash-card" style="border-left: 4px solid #D4A017; margin-bottom: 20px;">
                    <div style="font-size: 15px; color: #1A1A2E; font-weight: 600; margin-bottom: 6px;">⚠️ Required Dataset Missing</div>
                    <div style="font-size: 13.5px; color: #5A5A6A; line-height: 1.6; margin-bottom: 12px;">
                        The operational module requires the dataset <strong>{name}</strong> (filename: <code style="background: #F5F5F0; padding: 2px 6px; border-radius: 4px;">{filename}</code>) to proceed.
                    </div>
                    <div style="font-size: 13px; color: #8A8A9A; font-style: italic;">
                        <strong>Module Purpose:</strong> {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            uploaded_file = st.file_uploader(
                f"Upload {name} ({filename})", 
                type=["csv"], 
                key=f"uploader_{key}"
            )
            
            if uploaded_file is not None:
                try:
                    logger.info(f"Uploading file: {uploaded_file.name}")
                    try:
                        df = pd.read_csv(uploaded_file)
                    except UnicodeDecodeError:
                        try:
                            logger.info(f"Unicode decode failed, retrying upload with ISO-8859-1 encoding")
                            df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")
                        except UnicodeDecodeError:
                            logger.info(f"Unicode decode failed, retrying upload with cp1252 encoding")
                            df = pd.read_csv(uploaded_file, encoding="cp1252")
                    
                    # Ensure parent folder exists
                    filepath.parent.mkdir(parents=True, exist_ok=True)
                    
                    # Save to local datasets directory
                    df.to_csv(filepath, index=False)
                    logger.info(f"Successfully saved uploaded dataset to {filepath}")
                    st.success(f"✅ Successfully uploaded and saved **{filename}**!")
                    
                    # Clear caching for this file read
                    st.cache_data.clear()
                    
                    # Refresh page to continue execution automatically
                    st.rerun()
                except Exception as ex:
                    logger.error(f"Error handling upload for dataset '{name}': {str(ex)}")
                    st.error(f"Failed to process the uploaded file: {str(ex)}")
                    return None
            
            # Return None to pause page rendering until file is uploaded
            return None
            
        except Exception as e:
            logger.critical(f"Critical error in DatasetLoader: {str(e)}")
            st.error(f"An unexpected error occurred while loading the dataset: {str(e)}")
            return None
