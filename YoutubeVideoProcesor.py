import os
import yt_dlp
import cv2
import whisper
from pathlib import Path
import json
from typing import Dict, List, Optional
import subprocess
import tempfile
from datetime import datetime
import logging
import sys
from config import Config

class YouTubeVideoProcessor:
    """
    Comprehensive YouTube video processor for multimodal content extraction.
    
    This class handles the complete pipeline for YouTube video processing:
    - Downloads YouTube videos using yt-dlp
    - Extracts audio and transcribes using Whisper
    - Extracts video frames at specified intervals
    - Associates frames with text chunks based on timestamps
    - Handles metadata extraction and file management
    
    The processor maintains temporal alignment between audio transcription and visual frames,
    enabling multimodal analysis and retrieval.
    """
    
    def __init__(self, download_dir: str = None, log_level: str = None, whisper_model: str = None):
        """
        Initialize YouTube Video Processor with configurable parameters.
        
        Args:
            download_dir: Directory for downloaded files and processed output (uses config default if None)
            log_level: Logging verbosity level - DEBUG, INFO, WARNING, ERROR (uses config default if None)
            whisper_model: Whisper model name for transcription - tiny, base, small, medium, large (uses config default if None)
        
        Raises:
            Exception: If required dependencies (yt-dlp, whisper, ffmpeg, opencv) are not available
        """
        # Load configuration
        self.config = Config()
        
        # Set parameters with config fallbacks
        self.download_dir = Path(download_dir or self.config.get('processing.output_dir', 'downloads'))
        log_level = log_level or self.config.get('logging.level', 'INFO')
        whisper_model_name = whisper_model or self.config.get('models.whisper.name', 'base')
        
        # Create download directory if it doesn't exist
        os.makedirs(self.download_dir, exist_ok=True)
        
        # Setup logging
        self.logger = logging.getLogger(self.__class__.__name__)
        self.setup_logging(log_level)
        
        self.logger.info(f"YouTubeVideoProcessor initialized with download_dir: {self.download_dir}")
        
        # Test dependencies
        self.test_dependencies()
        
        # Initialize Whisper model
        try:
            self.logger.info(f"Loading Whisper model '{whisper_model_name}'...")
            self.whisper_model = whisper.load_model(whisper_model_name)
            self.logger.info(" Whisper model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load Whisper model: {str(e)}")
            self.whisper_model = None
    
    def setup_logging(self, log_level: str):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('youtube_processor.log')
            ]
        )
    
    def test_dependencies(self) -> bool:
        """
        Test if all required dependencies are properly installed
        
        Returns:
            bool: True if all dependencies are available, False otherwise
        """
        self.logger.info("Testing dependencies...")
        dependencies_ok = True
        
        # Test Whisper
        try:
            import whisper
            models = whisper.available_models()
            self.logger.info(f" Whisper is available. Models: {models}")
        except ImportError as e:
            self.logger.error(f" Whisper not available: {str(e)}")
            dependencies_ok = False
        except Exception as e:
            self.logger.error(f" Whisper error: {str(e)}")
            dependencies_ok = False
        
        # Test yt-dlp
        try:
            import yt_dlp
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                version = ydl._ydl.version
                self.logger.info(f" yt-dlp is available. Version: {version}")
        except ImportError as e:
            self.logger.error(f" yt-dlp not available: {str(e)}")
            dependencies_ok = False
        except Exception as e:
            self.logger.warning(f" yt-dlp available but version check failed: {str(e)}")
        
        # Test FFmpeg
        try:
            result = subprocess.run(['ffmpeg', '-version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                version_line = result.stdout.split('\n')[0]
                self.logger.info(f" FFmpeg is available. {version_line}")
            else:
                self.logger.error(f" FFmpeg test failed with return code: {result.returncode}")
                dependencies_ok = False
        except FileNotFoundError:
            self.logger.error(" FFmpeg not found in PATH")
            dependencies_ok = False
        except subprocess.TimeoutExpired:
            self.logger.error(" FFmpeg test timed out")
            dependencies_ok = False
        except Exception as e:
            self.logger.error(f" FFmpeg test error: {str(e)}")
            dependencies_ok = False
        
        # Test OpenCV
        try:
            import cv2
            version = cv2.__version__
            self.logger.info(f" OpenCV is available. Version: {version}")
        except ImportError as e:
            self.logger.error(f" OpenCV not available: {str(e)}")
            dependencies_ok = False
        except Exception as e:
            self.logger.error(f" OpenCV error: {str(e)}")
            dependencies_ok = False
        
        if dependencies_ok:
            self.logger.info("All dependencies are available")
        else:
            self.logger.error("Some dependencies are missing or not working properly")
        
        return dependencies_ok
        
    def extract_metadata(self, youtube_url: str) -> Dict:
        """
        Extract comprehensive metadata from YouTube video
        
        Args:
            youtube_url (str): YouTube video URL
            
        Returns:
            Dict: Video metadata including title, author, likes, views, etc.
        """
        self.logger.info(f"Extracting metadata from URL: {youtube_url}")
        
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract info without downloading
                self.logger.debug("Calling yt-dlp to extract video info...")
                info = ydl.extract_info(youtube_url, download=False)
                
                metadata = {
                    'video_id': info.get('id'),
                    'title': info.get('title'),
                    'author': info.get('uploader', info.get('channel')),
                    'channel_id': info.get('channel_id'),
                    'upload_date': info.get('upload_date'),
                    'duration': info.get('duration'),  # in seconds
                    'view_count': info.get('view_count'),
                    'like_count': info.get('like_count'),
                    'subscriber_count': info.get('subscriber_count'),
                    'description': info.get('description'),
                    'tags': info.get('tags', []),
                    'categories': info.get('categories', []),
                    'thumbnail_url': info.get('thumbnail'),
                    'webpage_url': info.get('webpage_url'),
                    'format_id': info.get('format_id'),
                    'fps': info.get('fps'),
                    'resolution': f"{info.get('width', 'Unknown')}x{info.get('height', 'Unknown')}",
                    'extracted_at': datetime.now().isoformat()
                }
                
                self.logger.info(f" Metadata extracted successfully")
                self.logger.info(f"  Title: {metadata['title']}")
                self.logger.info(f"  Duration: {metadata['duration']}s")
                self.logger.info(f"  Resolution: {metadata['resolution']}")
                self.logger.info(f"  View count: {metadata['view_count']}")
                
                print(f" Metadata extracted for: {metadata['title']}")
                return metadata
                
        except yt_dlp.DownloadError as e:
            error_msg = f"yt-dlp download error: {str(e)}"
            self.logger.error(error_msg)
            print(f" Download error: {str(e)}")
            return {}
        except yt_dlp.ExtractorError as e:
            error_msg = f"yt-dlp extractor error: {str(e)}"
            self.logger.error(error_msg)
            print(f" Extractor error: {str(e)}")
            return {}
        except Exception as e:
            error_msg = f"Unexpected error extracting metadata: {str(e)}"
            self.logger.error(error_msg)
            print(f" Error extracting metadata: {str(e)}")
            return {}

    def download_video(self, youtube_url: str, video_id: str = None) -> str:
        """
        Download YouTube video in best available quality
        
        Args:
            youtube_url (str): YouTube video URL
            video_id (str): Optional video ID for filename
            
        Returns:
            str: Path to downloaded video file
        """
        self.logger.info(f"Starting video download from URL: {youtube_url}")
        
        if not video_id:
            # Extract video ID from URL if not provided
            try:
                with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                    info = ydl.extract_info(youtube_url, download=False)
                    video_id = info.get('id')
                    self.logger.debug(f"Extracted video ID: {video_id}")
            except Exception as e:
                self.logger.error(f"Failed to extract video ID: {str(e)}")
                print(f" Failed to extract video ID: {str(e)}")
                return ""
        
        output_path = self.download_dir / f"{video_id}.%(ext)s"
        self.logger.debug(f"Output path template: {output_path}")
        
        ydl_opts = {
            'format': 'best[ext=mp4]/best',  # Prefer mp4, fallback to best available
            'outtmpl': str(output_path),
            'quiet': True,
        }
        
        try:
            self.logger.info("Starting yt-dlp download...")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([youtube_url])
                
            # Find the actual downloaded file
            video_file = None
            for ext in ['.mp4', '.webm', '.mkv', '.flv']:
                potential_file = self.download_dir / f"{video_id}{ext}"
                if potential_file.exists():
                    video_file = str(potential_file)
                    file_size = potential_file.stat().st_size
                    file_size_mb = file_size / (1024 * 1024)
                    self.logger.info(f"Found downloaded file: {video_file}")
                    self.logger.info(f"File size: {file_size_mb:.2f} MB ({file_size} bytes)")
                    print(f" Video downloaded: {video_file} ({file_size_mb:.2f} MB)")
                    break
            
            if video_file:
                return video_file
            else:
                error_msg = "Downloaded file not found after successful download"
                self.logger.error(error_msg)
                print(f" {error_msg}")
                return ""
                
        except yt_dlp.DownloadError as e:
            error_msg = f"yt-dlp download error: {str(e)}"
            self.logger.error(error_msg)
            print(f" Download error: {str(e)}")
            return ""
        except yt_dlp.ExtractorError as e:
            error_msg = f"yt-dlp extractor error: {str(e)}"
            self.logger.error(error_msg)
            print(f" Extractor error: {str(e)}")
            return ""
        except Exception as e:
            error_msg = f"Unexpected error downloading video: {str(e)}"
            self.logger.error(error_msg)
            print(f" Error downloading video: {str(e)}")
            return ""

    def extract_frames(self, video_path: str, interval_seconds: int = 2, 
                      max_frames: int = 1000, output_dir: str = None) -> List[str]:
        """
        Extract frames from video at specified intervals
        
        Args:
            video_path (str): Path to video file
            interval_seconds (int): Extract frame every N seconds
            max_frames (int): Maximum number of frames to extract
            output_dir (str): Directory to save frames (optional)
            
        Returns:
            List[str]: List of paths to extracted frame images
        """
        self.logger.info(f"Starting frame extraction from: {video_path}")
        self.logger.info(f"Parameters: interval={interval_seconds}s, max_frames={max_frames}")
        
        if not os.path.exists(video_path):
            error_msg = f"Video file not found: {video_path}"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return []
        
        # Log video file size
        try:
            file_size = os.path.getsize(video_path)
            file_size_mb = file_size / (1024 * 1024)
            self.logger.info(f"Video file size: {file_size_mb:.2f} MB")
        except Exception as e:
            self.logger.warning(f"Could not get video file size: {str(e)}")
        
        video_name = Path(video_path).stem
        if output_dir is None:
            frames_dir = self.download_dir / f"{video_name}_frames"
        else:
            frames_dir = Path(output_dir)
        
        frames_dir.mkdir(exist_ok=True)
        self.logger.info(f"Frames will be saved to: {frames_dir}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                error_msg = f"Failed to open video file: {video_path}"
                self.logger.error(error_msg)
                print(f" {error_msg}")
                return []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            self.logger.info(f"Video properties: duration={duration:.1f}s, fps={fps:.1f}, total_frames={total_frames}")
            
            frame_interval = int(fps * interval_seconds)  # frames to skip
            frame_paths = []
            
            frame_count = 0
            extracted_count = 0
            
            print(f" Video info: {duration:.1f}s, {fps:.1f}fps, extracting every {interval_seconds}s")
            
            while cap.isOpened() and extracted_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    self.logger.debug("End of video reached")
                    break
                
                # Extract frame at intervals
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps if fps > 0 else 0
                    frame_filename = f"frame_{extracted_count:04d}_t{timestamp:.1f}s.jpg"
                    frame_path = frames_dir / frame_filename
                    
                    # Save frame
                    success = cv2.imwrite(str(frame_path), frame)
                    if success:
                        # Log frame file size
                        try:
                            frame_size = frame_path.stat().st_size
                            self.logger.debug(f"Saved frame {extracted_count}: {frame_path} ({frame_size} bytes)")
                        except Exception as e:
                            self.logger.warning(f"Could not get frame file size: {str(e)}")
                        
                        frame_paths.append(str(frame_path))
                        extracted_count += 1
                        
                        if extracted_count % 50 == 0:
                            self.logger.info(f"Extracted {extracted_count} frames...")
                            print(f"  Extracted {extracted_count} frames...")
                    else:
                        self.logger.warning(f"Failed to save frame {extracted_count} to {frame_path}")
                
                frame_count += 1
            
            cap.release()
            
            total_size = sum(Path(fp).stat().st_size for fp in frame_paths if Path(fp).exists())
            total_size_mb = total_size / (1024 * 1024)
            
            self.logger.info(f" Frame extraction completed: {len(frame_paths)} frames, total size: {total_size_mb:.2f} MB")
            print(f" Extracted {len(frame_paths)} frames to {frames_dir} (Total: {total_size_mb:.2f} MB)")
            return frame_paths
            
        except cv2.error as e:
            error_msg = f"OpenCV error during frame extraction: {str(e)}"
            self.logger.error(error_msg)
            print(f" OpenCV error: {str(e)}")
            return []
        except Exception as e:
            error_msg = f"Unexpected error extracting frames: {str(e)}"
            self.logger.error(error_msg)
            print(f" Error extracting frames: {str(e)}")
            return []

    def extract_audio(self, video_path: str, output_dir: str = None) -> str:
        """
        Extract audio from video file
        
        Args:
            video_path (str): Path to video file
            output_dir (str): Directory to save audio file (optional)
            
        Returns:
            str: Path to extracted audio file
        """
        self.logger.info(f"Starting audio extraction from: {video_path}")
        
        if not os.path.exists(video_path):
            error_msg = f"Video file not found: {video_path}"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return ""
        
        # Log video file size
        try:
            file_size = os.path.getsize(video_path)
            file_size_mb = file_size / (1024 * 1024)
            self.logger.info(f"Input video file size: {file_size_mb:.2f} MB")
        except Exception as e:
            self.logger.warning(f"Could not get video file size: {str(e)}")
        
        video_name = Path(video_path).stem
        if output_dir is None:
            audio_dir = self.download_dir
        else:
            audio_dir = Path(output_dir)
        
        audio_dir.mkdir(exist_ok=True)
        audio_path = audio_dir / f"{video_name}.wav"
        self.logger.info(f"Audio will be saved to: {audio_path}")
        
        try:
            # Use FFmpeg to extract audio
            cmd = [
                'ffmpeg', '-i', video_path,
                '-vn',  # no video
                '-acodec', 'pcm_s16le',  # audio codec
                '-ar', '16000',  # sample rate (Whisper prefers 16kHz)
                '-ac', '1',  # mono
                '-y',  # overwrite output file
                str(audio_path)
            ]
            
            self.logger.debug(f"Running FFmpeg command: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                # Log success and file size
                try:
                    audio_size = audio_path.stat().st_size
                    audio_size_mb = audio_size / (1024 * 1024)
                    self.logger.info(f" Audio extracted successfully: {audio_path}")
                    self.logger.info(f"Audio file size: {audio_size_mb:.2f} MB ({audio_size} bytes)")
                    print(f" Audio extracted: {audio_path} ({audio_size_mb:.2f} MB)")
                except Exception as e:
                    self.logger.warning(f"Could not get audio file size: {str(e)}")
                    print(f" Audio extracted: {audio_path}")
                
                return str(audio_path)
            else:
                error_msg = f"FFmpeg failed with return code {result.returncode}"
                self.logger.error(error_msg)
                self.logger.error(f"FFmpeg stderr: {result.stderr}")
                print(f" FFmpeg error: {result.stderr}")
                return ""
                
        except subprocess.TimeoutExpired:
            error_msg = "FFmpeg audio extraction timed out (>5 minutes)"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return ""
        except FileNotFoundError:
            error_msg = "FFmpeg not found in PATH"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return ""
        except Exception as e:
            error_msg = f"Unexpected error extracting audio: {str(e)}"
            self.logger.error(error_msg)
            print(f" Error extracting audio: {str(e)}")
            return ""

    def transcribe_audio(self, audio_path: str, language: str = None, 
                        task: str = "transcribe") -> Dict:
        """
        Transcribe audio to text using Whisper
        
        Args:
            audio_path (str): Path to audio file
            language (str): Language code (e.g., 'en', 'es', 'fr') - auto-detect if None
            task (str): 'transcribe' or 'translate' (to English)
            
        Returns:
            Dict: Transcription result with text, segments, and metadata
        """
        self.logger.info(f"Starting audio transcription: {audio_path}")
        self.logger.info(f"Parameters: language={language}, task={task}")
        
        if not os.path.exists(audio_path):
            error_msg = f"Audio file not found: {audio_path}"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return {}
        
        if self.whisper_model is None:
            error_msg = "Whisper model not loaded"
            self.logger.error(error_msg)
            print(f" {error_msg}")
            return {}
        
        # Log audio file size
        try:
            file_size = os.path.getsize(audio_path)
            file_size_mb = file_size / (1024 * 1024)
            self.logger.info(f"Audio file size: {file_size_mb:.2f} MB")
        except Exception as e:
            self.logger.warning(f"Could not get audio file size: {str(e)}")
        
        try:
            print("🎤 Transcribing audio... (this may take a while)")
            self.logger.info("Starting Whisper transcription...")
            
            # Transcribe with Whisper
            result = self.whisper_model.transcribe(
                audio_path, 
                language=language,
                task=task,
                verbose=False
            )
            
            self.logger.debug("Whisper transcription completed, processing segments...")
            
            # Extract segments with timestamps
            segments = []
            for i, segment in enumerate(result['segments']):
                segment_data = {
                    'start': segment['start'],
                    'end': segment['end'],
                    'text': segment['text'].strip(),
                    'confidence': getattr(segment, 'confidence', None)
                }
                segments.append(segment_data)
                self.logger.debug(f"Segment {i}: {segment_data['start']:.1f}s - {segment_data['end']:.1f}s")
            
            transcription_result = {
                'full_text': result['text'].strip(),
                'language': result['language'],
                'segments': segments,
                'duration': segments[-1]['end'] if segments else 0
            }
            
            # Log transcription statistics
            total_chars = len(transcription_result['full_text'])
            words_count = len(transcription_result['full_text'].split())
            
            self.logger.info(f" Transcription completed successfully")
            self.logger.info(f"  Language detected: {transcription_result['language']}")
            self.logger.info(f"  Duration: {transcription_result['duration']:.1f}s")
            self.logger.info(f"  Segments: {len(segments)}")
            self.logger.info(f"  Text length: {total_chars} characters, {words_count} words")
            
            print(f" Transcription completed: {len(segments)} segments, {transcription_result['duration']:.1f}s")
            print(f"  Language: {transcription_result['language']}, {words_count} words")
            return transcription_result
            
        except Exception as e:
            error_msg = f"Error transcribing audio: {str(e)}"
            self.logger.error(error_msg)
            print(f" Error transcribing audio: {str(e)}")
            return {}

    def create_text_chunks(self, transcription_result: Dict, chunk_duration: float = 45.0, overlap_duration: float = 15.0) -> List[Dict]:
        """
        Split transcription into overlapping text chunks
        
        Args:
            transcription_result (Dict): Result from transcribe_audio method
            chunk_duration (float): Duration of each chunk in seconds (default: 45s)
            overlap_duration (float): Overlap between chunks in seconds (default: 15s)
            
        Returns:
            List[Dict]: List of text chunks with metadata
        """
        self.logger.info(f"Creating text chunks with duration={chunk_duration}s, overlap={overlap_duration}s")
        
        if not transcription_result or 'segments' not in transcription_result:
            self.logger.error("Invalid transcription result provided")
            return []
        
        segments = transcription_result['segments']
        if not segments:
            self.logger.warning("No segments found in transcription")
            return []
        
        total_duration = transcription_result.get('duration', segments[-1]['end'] if segments else 0)
        self.logger.info(f"Total transcription duration: {total_duration:.1f}s")
        
        chunks = []
        chunk_index = 0
        
        # Calculate step size (chunk duration minus overlap)
        step_size = chunk_duration - overlap_duration
        
        try:
            current_start = 0.0
            
            while current_start < total_duration:
                current_end = min(current_start + chunk_duration, total_duration)
                
                # Find segments that fall within this chunk's time range
                chunk_segments = []
                chunk_text_parts = []
                
                for segment in segments:
                    segment_start = segment['start']
                    segment_end = segment['end']
                    
                    # Check if segment overlaps with current chunk
                    if (segment_start < current_end and segment_end > current_start):
                        chunk_segments.append(segment)
                        chunk_text_parts.append(segment['text'].strip())
                
                # Create chunk if we have text
                if chunk_text_parts:
                    chunk_text = ' '.join(chunk_text_parts)
                    
                    # Calculate actual start and end times based on segments
                    actual_start = min(seg['start'] for seg in chunk_segments) if chunk_segments else current_start
                    actual_end = max(seg['end'] for seg in chunk_segments) if chunk_segments else current_end
                    
                    # Ensure chunk boundaries don't exceed the actual content
                    actual_start = max(actual_start, current_start)
                    actual_end = min(actual_end, current_end)
                    
                    chunk = {
                        'chunk_text': chunk_text,
                        'start_time': actual_start,
                        'end_time': actual_end,
                        'chunk_index': chunk_index
                    }
                    
                    chunks.append(chunk)
                    
                    self.logger.debug(f"Chunk {chunk_index}: {actual_start:.1f}s - {actual_end:.1f}s ({len(chunk_text)} chars)")
                    chunk_index += 1
                
                # Move to next chunk position
                current_start += step_size
                
                # Break if we've reached the end
                if current_start >= total_duration:
                    break
        
        except Exception as e:
            self.logger.error(f"Error creating text chunks: {str(e)}")
            return []
        
        self.logger.info(f"Created {len(chunks)} text chunks from transcription")
        
        # Log chunk statistics
        if chunks:
            avg_chunk_length = sum(len(chunk['chunk_text']) for chunk in chunks) / len(chunks)
            total_chars = sum(len(chunk['chunk_text']) for chunk in chunks)
            self.logger.info(f"Chunk statistics: avg_length={avg_chunk_length:.0f} chars, total={total_chars} chars")
        
        return chunks

    def associate_frames_with_chunks(self, frame_paths: List[str], text_chunks: List[Dict]) -> List[Dict]:
        """
        Associate extracted frames with text chunks based on timestamps
        
        Args:
            frame_paths (List[str]): List of frame file paths
            text_chunks (List[Dict]): List of text chunks with timing information
            
        Returns:
            List[Dict]: List of frame dictionaries with chunk association
        """
        self.logger.info(f"Associating {len(frame_paths)} frames with {len(text_chunks)} text chunks")
        
        if not frame_paths or not text_chunks:
            self.logger.warning("No frames or chunks provided for association")
            return []
        
        frame_data = []
        
        try:
            for frame_path in frame_paths:
                # Extract timestamp from filename (format: frame_XXXX_tYYYs.jpg)
                try:
                    filename = Path(frame_path).stem
                    if '_t' in filename and 's' in filename:
                        timestamp_str = filename.split('_t')[1].replace('s', '')
                        timestamp = float(timestamp_str)
                    else:
                        self.logger.warning(f"Could not extract timestamp from {filename}")
                        continue
                    
                    # Find the text chunk that contains this timestamp
                    chunk_id = None
                    chunk_index = None
                    
                    for chunk in text_chunks:
                        if chunk['start_time'] <= timestamp <= chunk['end_time']:
                            chunk_id = chunk.get('id', None)  # Database ID if available
                            chunk_index = chunk['chunk_index']
                            break
                    
                    # Create frame data dictionary
                    frame_info = {
                        'file_path': frame_path,
                        'timestamp': timestamp,
                        'chunk_id': chunk_id,
                        'chunk_index': chunk_index,
                        'filename': Path(frame_path).name
                    }
                    
                    frame_data.append(frame_info)
                    
                    if chunk_index is not None:
                        self.logger.debug(f"Frame at {timestamp:.1f}s associated with chunk {chunk_index}")
                    else:
                        self.logger.debug(f"Frame at {timestamp:.1f}s not associated with any chunk")
                    
                except (ValueError, IndexError) as e:
                    self.logger.warning(f"Error processing frame {frame_path}: {str(e)}")
                    continue
            
            # Log association statistics
            associated_frames = sum(1 for frame in frame_data if frame['chunk_index'] is not None)
            unassociated_frames = len(frame_data) - associated_frames
            
            self.logger.info(f"Frame association completed: {associated_frames} associated, {unassociated_frames} unassociated")
            
            if unassociated_frames > 0:
                self.logger.warning(f"{unassociated_frames} frames could not be associated with text chunks")
            
            return frame_data
            
        except Exception as e:
            self.logger.error(f"Error associating frames with chunks: {str(e)}")
            return []

    def process_video_complete(self, youtube_url: str, 
                              frame_interval: int = 2,
                              max_frames: int = 500) -> Dict:
        """
        Complete pipeline: extract metadata, download video, extract frames and transcribe
        
        Args:
            youtube_url (str): YouTube video URL
            frame_interval (int): Extract frame every N seconds
            max_frames (int): Maximum frames to extract
            
        Returns:
            Dict: Complete processing results
        """
        self.logger.info(f"Starting complete video processing pipeline")
        self.logger.info(f"URL: {youtube_url}")
        self.logger.info(f"Parameters: frame_interval={frame_interval}s, max_frames={max_frames}")
        
        print(f" Starting complete video processing for: {youtube_url}")
        
        # Step 1: Extract metadata
        self.logger.info("Step 1: Extracting metadata...")
        metadata = self.extract_metadata(youtube_url)
        if not metadata:
            error_msg = "Failed to extract metadata"
            self.logger.error(error_msg)
            return {'error': error_msg}
        
        video_id = metadata['video_id']
        self.logger.info(f"Video ID: {video_id}")
        
        # Step 2: Download video
        self.logger.info("Step 2: Downloading video...")
        video_path = self.download_video(youtube_url, video_id)
        if not video_path:
            error_msg = "Failed to download video"
            self.logger.error(error_msg)
            return {'error': error_msg}
        
        # Step 3: Extract frames
        self.logger.info("Step 3: Extracting frames...")
        frame_paths = self.extract_frames(video_path, frame_interval, max_frames)
        if not frame_paths:
            self.logger.warning("No frames were extracted")
        
        # Step 4: Extract audio
        self.logger.info("Step 4: Extracting audio...")
        audio_path = self.extract_audio(video_path)
        if not audio_path:
            error_msg = "Failed to extract audio"
            self.logger.error(error_msg)
            return {'error': error_msg}
        
        # Step 5: Transcribe audio
        self.logger.info("Step 5: Transcribing audio...")
        transcription = self.transcribe_audio(audio_path)
        if not transcription:
            error_msg = "Failed to transcribe audio"
            self.logger.error(error_msg)
            return {'error': error_msg}
        
        # Step 6: Create text chunks
        self.logger.info("Step 6: Creating text chunks...")
        text_chunks = self.create_text_chunks(transcription, chunk_duration=45.0, overlap_duration=15.0)
        if not text_chunks:
            self.logger.warning("No text chunks were created")
        
        # Step 7: Associate frames with text chunks
        self.logger.info("Step 7: Associating frames with text chunks...")
        frame_data = self.associate_frames_with_chunks(frame_paths, text_chunks)
        
        # Calculate total data sizes
        try:
            video_size = os.path.getsize(video_path) / (1024 * 1024)
            audio_size = os.path.getsize(audio_path) / (1024 * 1024)
            frames_size = sum(os.path.getsize(fp) for fp in frame_paths if os.path.exists(fp)) / (1024 * 1024)
            total_size = video_size + audio_size + frames_size
            
            self.logger.info(f"Data sizes - Video: {video_size:.2f}MB, Audio: {audio_size:.2f}MB, Frames: {frames_size:.2f}MB, Total: {total_size:.2f}MB")
        except Exception as e:
            self.logger.warning(f"Could not calculate data sizes: {str(e)}")
        
        # Compile results
        results = {
            'metadata': metadata,
            'video_path': video_path,
            'audio_path': audio_path,
            'frame_paths': frame_paths,
            'frame_data': frame_data,
            'transcription': transcription,
            'text_chunks': text_chunks,
            'processing_summary': {
                'total_frames_extracted': len(frame_paths),
                'frames_with_chunks': len([f for f in frame_data if f.get('chunk_index') is not None]),
                'transcription_duration': transcription.get('duration', 0),
                'language_detected': transcription.get('language', 'unknown'),
                'total_text_chunks': len(text_chunks),
                'video_size_mb': video_size if 'video_size' in locals() else 0,
                'audio_size_mb': audio_size if 'audio_size' in locals() else 0,
                'frames_size_mb': frames_size if 'frames_size' in locals() else 0,
                'total_size_mb': total_size if 'total_size' in locals() else 0
            }
        }
        
        self.logger.info("Complete video processing pipeline finished successfully!")
        self.logger.info(f"Summary: {len(frame_paths)} frames, {transcription.get('duration', 0):.1f}s transcription, {len(text_chunks)} chunks")
        self.logger.info(f"Frame-chunk associations: {len([f for f in frame_data if f.get('chunk_index') is not None])} frames linked to chunks")
        
        print("Complete video processing finished!")
        return results

# Example usage - COMMENTED OUT FOR PRODUCTION USE
# This module should be imported and used via process_video.py
if __name__ == "__main__":
    print("This module should be imported and used via process_video.py")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # # Initialize processor with debug logging
    # processor = YouTubeVideoProcessor(download_dir="youtube_downloads", log_level="DEBUG")
    # 
    # # Test dependencies first
    # print("\n=== Testing Dependencies ===")
    # if processor.test_dependencies():
    #     print("All dependencies are working!")
    # else:
    #     print("Some dependencies have issues. Check the logs for details.")
    #     print("You may need to install missing packages from requirements_final.txt")
    # 
    # # Example YouTube URL (replace with actual URL)
    # youtube_url = "https://youtu.be/3dhcmeOTZ_Q"
    # 
    # # Option 1: Run individual functions
    # print("\n=== Individual Function Examples ===")
    # 
    # # Extract just metadata
    # metadata = processor.extract_metadata(youtube_url)
    # if metadata:
    #     print(f"Title: {metadata.get('title', 'Unknown')}")
    #     print(f"Duration: {metadata.get('duration', 0)}s")
    # 
    # # Option 2: Run complete pipeline
    # print("\n=== Complete Pipeline ===")
    # results = processor.process_video_complete(
    #     youtube_url=youtube_url,
    #     frame_interval=3,  # Extract frame every 3 seconds
    #     max_frames=200     # Maximum 200 frames
    # )
    # 
    # if 'error' not in results:
    #     print(f"Processing complete!")
    #     summary = results['processing_summary']
    #     print(f"Extracted {summary['total_frames_extracted']} frames")
    #     print(f"Transcribed {summary['transcription_duration']:.1f} seconds of audio")
    #     print(f"Detected language: {summary['language_detected']}")
    #     print(f"Total data size: {summary.get('total_size_mb', 0):.2f} MB")
    # else:
    #     print(f"Error: {results['error']}")
    #     print("Check the logs for detailed error information.")