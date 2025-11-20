import os
from pathlib import Path
from typing import Dict, Any
import json

class Config:
    """Central configuration class for the Video RAG system"""
    
    # Default configuration values
    DEFAULT_CONFIG = {
        # Database settings
        "database": {
            "sql_db_path": "youtube_rag.db",
            "vector_db_path": "./chroma_db",
            "enable_foreign_keys": True,
            "enable_wal_mode": True,
            "connection_timeout": 30,
            "enable_enhanced_features": True
        },
        
        # Enhanced database features for vulnerability fixes
        "database_integrity": {
            "enforce_foreign_keys": True,
            "atomic_transactions": True,
            "concurrent_access_control": True,
            "consistency_validation": True,
            "auto_integrity_checks": True,
            "integrity_check_interval": 3600  # seconds
        },
        
        # File paths and directories
        "paths": {
            "output_dir": "./processed_videos",
            "download_dir": "processed_videos",
            "temp_dir": "./temp"
        },
        
        # AI Models
        "models": {
            "llm_model": "gpt-4o",
            "text_embedding_model": "all-MiniLM-L6-v2", 
            "image_embedding_model": "clip-ViT-B-32",
            "whisper_model": "base"
        },
        
        # Processing settings
        "processing": {
            "batch_size": 16,
            "max_tokens": 1000,
            "temperature": 0.7,
            "enable_visual_analysis": True,
            "frame_extraction_interval": 2.0  # seconds
        },
        
        # Query settings
        "query": {
            "default_top_k": 8,
            "max_results": 50,
            "confidence_threshold": 0.3
        },
        
        # Logging
        "logging": {
            "level": "INFO",
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        },
        
        # File formats and naming
        "formats": {
            "image_format": "jpg",
            "frame_filename_pattern": "frame_{count:04d}_t{timestamp:.1f}s.{ext}",
            "transcription_filename_pattern": "{video_id}_transcription_data.json",
            "frames_dir_pattern": "{video_id}_frames"
        },
        
        # API settings
        "api": {
            "openai_base_url": "https://api.openai.com/v1/chat/completions",
            "max_retries": 3,
            "timeout": 30
        }
    }
    
    def __init__(self, config_file: str = None):
        """
        Initialize configuration
        
        Args:
            config_file: Optional path to JSON config file
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        # Load from file if provided
        if config_file and os.path.exists(config_file):
            self.load_from_file(config_file)
        
        # Override with environment variables
        self.load_from_env()
    
    def load_from_file(self, config_file: str):
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                file_config = json.load(f)
                self._deep_update(self.config, file_config)
        except Exception as e:
            print(f"Warning: Could not load config file {config_file}: {e}")
    
    def load_from_env(self):
        """Load configuration from environment variables"""
        
        # Database settings
        if os.getenv("VIDEO_RAG_SQL_DB_PATH"):
            self.config["database"]["sql_db_path"] = os.getenv("VIDEO_RAG_SQL_DB_PATH")
        if os.getenv("VIDEO_RAG_VECTOR_DB_PATH"):
            self.config["database"]["vector_db_path"] = os.getenv("VIDEO_RAG_VECTOR_DB_PATH")
            
        # Paths
        if os.getenv("VIDEO_RAG_OUTPUT_DIR"):
            self.config["paths"]["output_dir"] = os.getenv("VIDEO_RAG_OUTPUT_DIR")
        if os.getenv("VIDEO_RAG_DOWNLOAD_DIR"):
            self.config["paths"]["download_dir"] = os.getenv("VIDEO_RAG_DOWNLOAD_DIR")
            
        # Models
        if os.getenv("VIDEO_RAG_LLM_MODEL"):
            self.config["models"]["llm_model"] = os.getenv("VIDEO_RAG_LLM_MODEL")
        if os.getenv("VIDEO_RAG_TEXT_EMBEDDING_MODEL"):
            self.config["models"]["text_embedding_model"] = os.getenv("VIDEO_RAG_TEXT_EMBEDDING_MODEL")
        if os.getenv("VIDEO_RAG_IMAGE_EMBEDDING_MODEL"):
            self.config["models"]["image_embedding_model"] = os.getenv("VIDEO_RAG_IMAGE_EMBEDDING_MODEL")
        if os.getenv("VIDEO_RAG_WHISPER_MODEL"):
            self.config["models"]["whisper_model"] = os.getenv("VIDEO_RAG_WHISPER_MODEL")
        
        # Processing
        if os.getenv("VIDEO_RAG_BATCH_SIZE"):
            self.config["processing"]["batch_size"] = int(os.getenv("VIDEO_RAG_BATCH_SIZE"))
        if os.getenv("VIDEO_RAG_ENABLE_VISUAL_ANALYSIS"):
            self.config["processing"]["enable_visual_analysis"] = os.getenv("VIDEO_RAG_ENABLE_VISUAL_ANALYSIS").lower() == "true"
            
        # Logging
        if os.getenv("VIDEO_RAG_LOG_LEVEL"):
            self.config["logging"]["level"] = os.getenv("VIDEO_RAG_LOG_LEVEL")
    
    def _deep_update(self, base_dict: Dict, update_dict: Dict):
        """Recursively update nested dictionary"""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def get(self, key_path: str, default=None):
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Dot-separated path like "database.sql_db_path"
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        value = self.config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any):
        """
        Set configuration value using dot notation
        
        Args:
            key_path: Dot-separated path like "database.sql_db_path"
            value: Value to set
        """
        keys = key_path.split('.')
        config_ref = self.config
        
        for key in keys[:-1]:
            if key not in config_ref:
                config_ref[key] = {}
            config_ref = config_ref[key]
        
        config_ref[keys[-1]] = value
    
    def save_to_file(self, config_file: str):
        """Save current configuration to JSON file"""
        try:
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            print(f"Error saving config file {config_file}: {e}")
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return self.config["database"]
    
    def get_paths_config(self) -> Dict[str, Any]:
        """Get paths configuration"""
        return self.config["paths"]
    
    def get_models_config(self) -> Dict[str, Any]:
        """Get models configuration"""
        return self.config["models"]
    
    def get_processing_config(self) -> Dict[str, Any]:
        """Get processing configuration"""
        return self.config["processing"]
    
    def get_query_config(self) -> Dict[str, Any]:
        """Get query configuration"""
        return self.config["query"]
    
    def get_formats_config(self) -> Dict[str, Any]:
        """Get formats configuration"""
        return self.config["formats"]
    
    def __str__(self) -> str:
        """String representation of configuration"""
        return json.dumps(self.config, indent=2)


# Global configuration instance
config = Config()

# Convenience functions
def get_config() -> Config:
    """Get the global configuration instance"""
    return config

def load_config(config_file: str = None) -> Config:
    """Load configuration from file"""
    global config
    config = Config(config_file)
    return config


# Main function commented out - this module should be imported only
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # # Test the configuration system
    # print("Default Configuration:")
    # print(config)
    # 
    # # Test getting values
    # print(f"\nSQL DB Path: {config.get('database.sql_db_path')}")
    # print(f"LLM Model: {config.get('models.llm_model')}")
    # print(f"Output Dir: {config.get('paths.output_dir')}")
    # 
    # # Test setting values
    # config.set('models.llm_model', 'gpt-4')
    # print(f"Updated LLM Model: {config.get('models.llm_model')}")
