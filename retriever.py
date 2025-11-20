import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
from config import Config

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from database_models import Database, Video, TextChunk, Frame
from sqlalchemy import and_, or_

# Import image analysis for visual descriptions
try:
    from image_analysis import ImageAnalysisDB
except ImportError:
    ImageAnalysisDB = None

# Import vector database for semantic search
try:
    from vector_database import VectorDB
except ImportError:
    print("Warning: VectorDB not found, semantic search will be limited")
    VectorDB = None

@dataclass
class TemporalContent:
    """
    Data class to hold temporal content retrieval results
    """
    chunks: List[Dict[str, Any]]
    frames: List[Dict[str, Any]]
    time_range: Dict[str, float]
    video_metadata: Dict[str, Any]
    total_duration: float

@dataclass
class SemanticContent:
    """
    Data class to hold semantic search results
    """
    text_results: List[Dict[str, Any]]
    image_results: List[Dict[str, Any]]
    query_text: str
    search_metadata: Dict[str, Any]
    combined_score: float = 0.0

class TemporalRetriever:
    """
    Retriever class for timestamp-based content retrieval
    
    Features:
    - Retrieve content by specific timestamp with context
    - Retrieve content within time ranges
    - Get text chunks and frames from SQL database
    - Format results for LLM consumption
    - Handle temporal context expansion
    """
    
    def __init__(self, 
                 sql_db: Database, 
                 vector_db: Optional[Any] = None,
                 log_level: str = None,
                 output_dir: str = None):
        """
        Initialize the temporal retriever
        
        Args:
            sql_db (Database): SQL database connection
            vector_db (Optional[Any]): Vector database connection (for future use)
            log_level (str): Logging level (defaults to config)
            output_dir (str): Directory for processed videos (defaults to config)
        """
        # Load configuration
        self.config = Config()
        
        # Set parameters with config fallbacks
        log_level = log_level or self.config.get('logging.level', 'INFO')
        self.output_dir = output_dir or self.config.get('processing.output_dir', 'processed_videos')
        
        self.sql_db = sql_db
        self.vector_db = vector_db
        
        # Setup logging first
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        # Initialize image analysis database for visual descriptions
        try:
            if ImageAnalysisDB:
                self.image_db = ImageAnalysisDB()
                self.logger.info(" ImageAnalysisDB connected for visual content")
            else:
                self.image_db = None
                self.logger.warning(" ImageAnalysisDB not available - visual content will be limited")
        except Exception as e:
            self.logger.warning(f" Failed to initialize ImageAnalysisDB: {e}")
            self.image_db = None
        
        self.logger.info(" TemporalRetriever initialized")
    
    def retrieve_by_timestamp(self, 
                             video_id: str, 
                             timestamp: float, 
                             context_seconds: float = 30) -> TemporalContent:
        """
        Retrieve content around a specific timestamp
        
        Args:
            video_id (str): Video identifier
            timestamp (float): Target timestamp in seconds
            context_seconds (float): Context window around timestamp
            
        Returns:
            TemporalContent: Retrieved content with metadata
        """
        self.logger.info(f" Retrieving content at timestamp {timestamp}s (±{context_seconds}s context)")
        
        # Calculate time range
        start_time = max(0, timestamp - context_seconds / 2)
        end_time = timestamp + context_seconds / 2
        
        return self.retrieve_by_time_range(video_id, start_time, end_time)
    
    def retrieve_by_time_range(self, 
                              video_id: str, 
                              start_time: float, 
                              end_time: float) -> TemporalContent:
        """
        Retrieve content within a specific time range
        
        Args:
            video_id (str): Video identifier
            start_time (float): Start time in seconds
            end_time (float): End time in seconds
            
        Returns:
            TemporalContent: Retrieved content with metadata
        """
        try:
            self.logger.info(f" Retrieving content from {start_time:.1f}s to {end_time:.1f}s")
            
            # Get video metadata
            video_metadata = self._get_video_metadata(video_id)
            if not video_metadata:
                self.logger.warning(f"Video {video_id} not found in database")
                return TemporalContent(
                    chunks=[], frames=[], 
                    time_range={'start': start_time, 'end': end_time},
                    video_metadata={}, total_duration=0
                )
            
            # Get chunks and frames in time range
            chunks = self._get_chunks_in_timerange(video_id, start_time, end_time)
            frames = self._get_frames_in_timerange(video_id, start_time, end_time)
            
            self.logger.info(f" Retrieved {len(chunks)} chunks and {len(frames)} frames")
            
            return TemporalContent(
                chunks=chunks,
                frames=frames,
                time_range={'start': start_time, 'end': end_time},
                video_metadata=video_metadata,
                total_duration=end_time - start_time
            )
            
        except Exception as e:
            self.logger.error(f" Failed to retrieve temporal content: {str(e)}")
            return TemporalContent(
                chunks=[], frames=[], 
                time_range={'start': start_time, 'end': end_time},
                video_metadata={}, total_duration=0
            )
    
    def _get_video_metadata(self, video_id: str) -> Dict[str, Any]:
        """Get video metadata from database"""
        try:
            session = self.sql_db.get_session()
            try:
                video = session.query(Video).filter_by(video_id=video_id).first()
                if video:
                    return {
                        'id': video.id,
                        'video_id': video.video_id,
                        'title': video.title,
                        'duration': video.duration,
                        'channel': video.channel,
                        'upload_date': video.upload_date,
                        'created_at': video.created_at.isoformat() if video.created_at else None
                    }
                return {}
            finally:
                session.close()
        except Exception as e:
            self.logger.error(f"Failed to get video metadata: {str(e)}")
            return {}
    
    def _get_chunks_in_timerange(self, 
                                video_id: str, 
                                start_time: float, 
                                end_time: float) -> List[Dict[str, Any]]:
        """
        Get text chunks that overlap with the specified time range
        First tries database, then falls back to transcription JSON files
        
        Args:
            video_id (str): Video identifier
            start_time (float): Start time in seconds
            end_time (float): End time in seconds
            
        Returns:
            List[Dict[str, Any]]: List of chunk data
        """
        try:
            # First try to get chunks from database
            db_chunks = self._get_chunks_from_database(video_id, start_time, end_time)
            
            # If we have substantial database content, use it
            if len(db_chunks) > 0:
                # Check if chunks look like real content (not test data)
                has_real_content = any(
                    len(chunk.get('chunk_text', '')) > 50 and 
                    'test' not in chunk.get('chunk_text', '').lower() 
                    for chunk in db_chunks
                )
                
                if has_real_content:
                    self.logger.debug(f"Found {len(db_chunks)} real chunks from database")
                    return db_chunks
            
            # Fall back to transcription JSON file
            self.logger.info(f"Database has limited content, loading from transcription file")
            json_chunks = self._get_chunks_from_transcription_json(video_id, start_time, end_time)
            
            if json_chunks:
                self.logger.debug(f"Found {len(json_chunks)} chunks from transcription JSON")
                return json_chunks
            
            # Return database chunks as final fallback
            return db_chunks
                
        except Exception as e:
            self.logger.error(f"Failed to get chunks in time range: {str(e)}")
            return []

    def _get_chunks_from_database(self, 
                                 video_id: str, 
                                 start_time: float, 
                                 end_time: float) -> List[Dict[str, Any]]:
        """
        Get text chunks from database that overlap with the specified time range
        """
        try:
            session = self.sql_db.get_session()
            try:
                # Query chunks that overlap with the time range
                # A chunk overlaps if: chunk_start < range_end AND chunk_end > range_start
                chunks = session.query(TextChunk).filter(
                    and_(
                        TextChunk.video_id == video_id,
                        TextChunk.start_time < end_time,
                        TextChunk.end_time > start_time
                    )
                ).order_by(TextChunk.start_time).all()
                
                chunk_list = []
                for chunk in chunks:
                    chunk_data = {
                        'id': chunk.id,
                        'chunk_index': chunk.chunk_index,
                        'chunk_text': chunk.chunk_text,
                        'start_time': chunk.start_time,
                        'end_time': chunk.end_time,
                        'duration': chunk.end_time - chunk.start_time,
                        'overlap_start': max(chunk.start_time, start_time),
                        'overlap_end': min(chunk.end_time, end_time),
                        'created_at': chunk.created_at.isoformat() if chunk.created_at else None,
                        'source': 'database'
                    }
                    
                    # Calculate overlap percentage
                    overlap_duration = chunk_data['overlap_end'] - chunk_data['overlap_start']
                    chunk_duration = chunk.end_time - chunk.start_time
                    chunk_data['overlap_percentage'] = (overlap_duration / chunk_duration) * 100 if chunk_duration > 0 else 0
                    
                    chunk_list.append(chunk_data)
                
                return chunk_list
                
            finally:
                session.close()
                
        except Exception as e:
            self.logger.error(f"Failed to get chunks from database: {str(e)}")
            return []

    def _get_chunks_from_transcription_json(self, 
                                           video_id: str, 
                                           start_time: float, 
                                           end_time: float) -> List[Dict[str, Any]]:
        """
        Get text chunks from transcription JSON file that overlap with the specified time range
        """
        try:
            # Look for transcription JSON file
            transcription_file = Path(f"{self.output_dir}/{video_id}_transcription_data.json")
            
            if not transcription_file.exists():
                self.logger.warning(f"Transcription file not found: {transcription_file}")
                return []
            
            # Load transcription data
            with open(transcription_file, 'r', encoding='utf-8') as f:
                transcription_data = json.load(f)
            
            segments = transcription_data.get('transcription', {}).get('segments', [])
            
            if not segments:
                self.logger.warning(f"No transcription segments found in {transcription_file}")
                return []
            
            # Filter segments that overlap with time range
            overlapping_segments = []
            for segment in segments:
                seg_start = float(segment.get('start', 0))
                seg_end = float(segment.get('end', seg_start))
                
                # Check if segment overlaps with time range
                if seg_start < end_time and seg_end > start_time:
                    overlapping_segments.append(segment)
            
            # Group segments into meaningful chunks (combine short segments)
            chunks = self._group_segments_into_chunks(overlapping_segments, start_time, end_time)
            
            self.logger.info(f"Found {len(overlapping_segments)} segments, grouped into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            self.logger.error(f"Failed to get chunks from transcription JSON: {str(e)}")
            return []

    def _group_segments_into_chunks(self, 
                                   segments: List[Dict], 
                                   start_time: float, 
                                   end_time: float) -> List[Dict[str, Any]]:
        """
        Group transcription segments into meaningful chunks for better context
        """
        if not segments:
            return []
        
        chunks = []
        current_chunk = {
            'texts': [],
            'start_time': None,
            'end_time': None
        }
        
        # Target chunk duration (combine segments up to ~15 seconds for better context)
        target_chunk_duration = 15.0
        
        for segment in segments:
            seg_start = float(segment.get('start', 0))
            seg_end = float(segment.get('end', seg_start))
            seg_text = segment.get('text', '').strip()
            
            if not seg_text:
                continue
            
            # Start new chunk if this is the first segment
            if current_chunk['start_time'] is None:
                current_chunk['start_time'] = seg_start
                current_chunk['end_time'] = seg_end
                current_chunk['texts'].append(seg_text)
            else:
                # Check if we should continue current chunk or start new one
                potential_duration = seg_end - current_chunk['start_time']
                
                if potential_duration <= target_chunk_duration:
                    # Continue current chunk
                    current_chunk['end_time'] = seg_end
                    current_chunk['texts'].append(seg_text)
                else:
                    # Finalize current chunk and start new one
                    if current_chunk['texts']:
                        chunks.append(self._create_chunk_from_segments(current_chunk, len(chunks)))
                    
                    # Start new chunk
                    current_chunk = {
                        'texts': [seg_text],
                        'start_time': seg_start,
                        'end_time': seg_end
                    }
        
        # Add final chunk
        if current_chunk['texts']:
            chunks.append(self._create_chunk_from_segments(current_chunk, len(chunks)))
        
        return chunks

    def _create_chunk_from_segments(self, chunk_data: Dict, chunk_index: int) -> Dict[str, Any]:
        """
        Create a standardized chunk dictionary from grouped segments
        """
        combined_text = ' '.join(chunk_data['texts'])
        start_time = chunk_data['start_time']
        end_time = chunk_data['end_time']
        
        return {
            'id': f"json_chunk_{chunk_index}",
            'chunk_index': chunk_index,
            'chunk_text': combined_text,
            'start_time': start_time,
            'end_time': end_time,
            'duration': end_time - start_time,
            'overlap_start': start_time,
            'overlap_end': end_time,
            'overlap_percentage': 100.0,  # Full overlap since we filtered for overlapping segments
            'source': 'transcription_json',
            'segment_count': len(chunk_data['texts']),
            'created_at': datetime.now().isoformat()
        }
    
    def _get_frames_in_timerange(self, 
                                video_id: str, 
                                start_time: float, 
                                end_time: float) -> List[Dict[str, Any]]:
        """
        Get frames that fall within the specified time range
        
        Args:
            video_id (str): Video identifier
            start_time (float): Start time in seconds
            end_time (float): End time in seconds
            
        Returns:
            List[Dict[str, Any]]: List of frame data
        """
        try:
            session = self.sql_db.get_session()
            try:
                # Query frames within the time range
                frames = session.query(Frame).filter(
                    and_(
                        Frame.video_id == video_id,
                        Frame.timestamp >= start_time,
                        Frame.timestamp <= end_time
                    )
                ).order_by(Frame.timestamp).all()
                
                frame_list = []
                for frame in frames:
                    frame_data = {
                        'id': frame.id,
                        'file_path': frame.file_path,
                        'timestamp': frame.timestamp,
                        'exists': os.path.exists(frame.file_path) if frame.file_path else False,
                        'relative_position': ((frame.timestamp - start_time) / (end_time - start_time)) * 100 if end_time > start_time else 0,
                        'chunk_id': frame.chunk_id,
                        'created_at': frame.created_at.isoformat() if frame.created_at else None
                    }
                    
                    # Add file info if exists
                    if frame_data['exists']:
                        try:
                            file_stat = os.stat(frame.file_path)
                            frame_data['file_size'] = file_stat.st_size
                            frame_data['file_modified'] = datetime.fromtimestamp(file_stat.st_mtime).isoformat()
                        except Exception:
                            pass
                    
                    # Construct actual image path (in case database path is incorrect)
                    actual_image_path = self._find_actual_image_path(video_id, frame.timestamp)
                    if actual_image_path:
                        frame_data['actual_image_path'] = actual_image_path
                        frame_data['image_exists'] = True
                    else:
                        frame_data['actual_image_path'] = frame_data['file_path']
                        frame_data['image_exists'] = frame_data['exists']
                    
                    # Add visual analysis data if available
                    if self.image_db:
                        try:
                            # Search for visual analysis around this timestamp (±1 second tolerance)
                            visual_analyses = self.image_db.search_by_content(video_id, "")
                            
                            # Find the analysis closest to this frame's timestamp
                            best_analysis = None
                            min_time_diff = float('inf')
                            
                            for analysis in visual_analyses:
                                time_diff = abs(analysis.get('timestamp', 0) - frame.timestamp)
                                if time_diff < min_time_diff and time_diff <= 2.0:  # Within 2 seconds
                                    min_time_diff = time_diff
                                    best_analysis = analysis
                            
                            if best_analysis:
                                frame_data['description'] = best_analysis.get('description', '')
                                frame_data['content_type'] = best_analysis.get('content_type', 'unknown')
                                frame_data['key_objects'] = best_analysis.get('key_objects', [])
                                frame_data['visible_text'] = best_analysis.get('visible_text', '')
                                frame_data['visual_elements'] = best_analysis.get('visual_elements', [])
                                frame_data['likely_topic'] = best_analysis.get('likely_topic', '')
                                frame_data['has_visual_analysis'] = True
                                # Include video_id for image path construction
                                frame_data['video_id'] = video_id
                            else:
                                frame_data['description'] = ''
                                frame_data['has_visual_analysis'] = False
                                frame_data['video_id'] = video_id
                                
                        except Exception as e:
                            self.logger.debug(f"Failed to get visual analysis for frame {frame.timestamp}s: {e}")
                            frame_data['description'] = ''
                            frame_data['has_visual_analysis'] = False
                            frame_data['video_id'] = video_id
                    else:
                        frame_data['description'] = ''
                        frame_data['has_visual_analysis'] = False
                        frame_data['video_id'] = video_id
                    
                    frame_list.append(frame_data)
                
                self.logger.debug(f"Found {len(frame_list)} frames in time range {start_time:.1f}-{end_time:.1f}s")
                return frame_list
                
            finally:
                session.close()
                
        except Exception as e:
            self.logger.error(f"Failed to get frames in time range: {str(e)}")
            return []
    
    def format_temporal_context(self, 
                               chunks: List[Dict[str, Any]], 
                               frames: List[Dict[str, Any]],
                               include_metadata: bool = True) -> Dict[str, Any]:
        """
        Format retrieved temporal content for LLM consumption
        
        Args:
            chunks (List[Dict]): Text chunks
            frames (List[Dict]): Frame data
            include_metadata (bool): Whether to include detailed metadata
            
        Returns:
            Dict[str, Any]: Formatted context for LLM
        """
        try:
            # Sort content by timestamp
            sorted_chunks = sorted(chunks, key=lambda x: x['start_time'])
            sorted_frames = sorted(frames, key=lambda x: x['timestamp'])
            
            # Build timeline
            timeline = []
            
            # Merge chunks and frames into timeline
            chunk_idx = 0
            frame_idx = 0
            
            while chunk_idx < len(sorted_chunks) or frame_idx < len(sorted_frames):
                next_chunk_time = sorted_chunks[chunk_idx]['start_time'] if chunk_idx < len(sorted_chunks) else float('inf')
                next_frame_time = sorted_frames[frame_idx]['timestamp'] if frame_idx < len(sorted_frames) else float('inf')
                
                if next_chunk_time <= next_frame_time:
                    # Add chunk to timeline
                    chunk = sorted_chunks[chunk_idx]
                    timeline.append({
                        'type': 'text',
                        'timestamp': chunk['start_time'],
                        'end_timestamp': chunk['end_time'],
                        'content': chunk['chunk_text'],
                        'duration': chunk['duration'],
                        'chunk_index': chunk['chunk_index'],
                        'overlap_percentage': chunk.get('overlap_percentage', 100)
                    })
                    chunk_idx += 1
                else:
                    # Add frame to timeline
                    frame = sorted_frames[frame_idx]
                    timeline.append({
                        'type': 'image',
                        'timestamp': frame['timestamp'],
                        'file_path': frame['file_path'],
                        'exists': frame['exists'],
                        'relative_position': frame.get('relative_position', 0)
                    })
                    frame_idx += 1
            
            # Calculate time range
            all_times = []
            if chunks:
                all_times.extend([c['start_time'] for c in chunks])
                all_times.extend([c['end_time'] for c in chunks])
            if frames:
                all_times.extend([f['timestamp'] for f in frames])
            
            time_range = {
                'start': min(all_times) if all_times else 0,
                'end': max(all_times) if all_times else 0
            }
            time_range['duration'] = time_range['end'] - time_range['start']
            
            # Build formatted context
            formatted_context = {
                'temporal_content': {
                    'time_range': time_range,
                    'timeline': timeline,
                    'summary': {
                        'total_chunks': len(chunks),
                        'total_frames': len(frames),
                        'total_items': len(timeline),
                        'time_span': f"{time_range['duration']:.1f} seconds"
                    }
                }
            }
            
            # Add detailed metadata if requested
            if include_metadata:
                formatted_context['metadata'] = {
                    'chunks': [
                        {
                            'start': c['start_time'],
                            'end': c['end_time'],
                            'text_preview': c['chunk_text'][:100] + '...' if len(c['chunk_text']) > 100 else c['chunk_text'],
                            'overlap_percentage': c.get('overlap_percentage', 100)
                        } for c in sorted_chunks
                    ],
                    'frames': [
                        {
                            'timestamp': f['timestamp'],
                            'path': f['file_path'],
                            'exists': f['exists'],
                            'position': f"{f.get('relative_position', 0):.1f}%"
                        } for f in sorted_frames
                    ]
                }
            
            # Create text summary for LLM
            text_content = []
            frame_references = []
            
            for item in timeline:
                if item['type'] == 'text':
                    timestamp_str = self._format_timestamp(item['timestamp'])
                    text_content.append(f"[{timestamp_str}] {item['content']}")
                elif item['type'] == 'image' and item['exists']:
                    timestamp_str = self._format_timestamp(item['timestamp'])
                    frame_references.append(f"[{timestamp_str}] Frame: {item['file_path']}")
            
            formatted_context['llm_context'] = {
                'text_content': '\n\n'.join(text_content),
                'frame_references': '\n'.join(frame_references),
                'context_summary': f"Content spanning {time_range['duration']:.1f} seconds with {len(chunks)} text segments and {len(frames)} visual frames."
            }
            
            return formatted_context
            
        except Exception as e:
            self.logger.error(f"Failed to format temporal context: {str(e)}")
            return {
                'temporal_content': {'timeline': [], 'summary': {}},
                'llm_context': {'text_content': '', 'frame_references': '', 'context_summary': 'Error formatting content'}
            }
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as MM:SS"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def get_temporal_statistics(self, video_id: str) -> Dict[str, Any]:
        """
        Get temporal distribution statistics for a video
        
        Args:
            video_id (str): Video identifier
            
        Returns:
            Dict[str, Any]: Temporal statistics
        """
        try:
            session = self.sql_db.get_session()
            try:
                # Get video metadata
                video = session.query(Video).filter_by(video_id=video_id).first()
                if not video:
                    return {}
                
                # Get chunk statistics
                chunks = session.query(TextChunk).filter_by(video_id=video_id).all()
                frames = session.query(Frame).filter_by(video_id=video_id).all()
                
                chunk_stats = {
                    'count': len(chunks),
                    'total_duration': sum(c.end_time - c.start_time for c in chunks),
                    'average_duration': sum(c.end_time - c.start_time for c in chunks) / len(chunks) if chunks else 0,
                    'coverage_percentage': (sum(c.end_time - c.start_time for c in chunks) / video.duration) * 100 if video.duration > 0 else 0
                }
                
                frame_stats = {
                    'count': len(frames),
                    'time_span': max(f.timestamp for f in frames) - min(f.timestamp for f in frames) if frames else 0,
                    'average_interval': (max(f.timestamp for f in frames) - min(f.timestamp for f in frames)) / (len(frames) - 1) if len(frames) > 1 else 0,
                    'existing_files': sum(1 for f in frames if os.path.exists(f.file_path))
                }
                
                return {
                    'video': {
                        'duration': video.duration,
                        'title': video.title
                    },
                    'chunks': chunk_stats,
                    'frames': frame_stats,
                    'temporal_density': {
                        'chunks_per_minute': (len(chunks) / video.duration) * 60 if video.duration > 0 else 0,
                        'frames_per_minute': (len(frames) / video.duration) * 60 if video.duration > 0 else 0
                    }
                }
                
            finally:
                session.close()
                
        except Exception as e:
            self.logger.error(f"Failed to get temporal statistics: {str(e)}")
            return {}
    
    def find_content_around_keywords(self, 
                                   video_id: str, 
                                   keywords: List[str], 
                                   context_seconds: float = 15) -> List[TemporalContent]:
        """
        Find temporal content around keywords in text chunks
        
        Args:
            video_id (str): Video identifier
            keywords (List[str]): Keywords to search for
            context_seconds (float): Context window around matches
            
        Returns:
            List[TemporalContent]: List of temporal content around keyword matches
        """
        try:
            session = self.sql_db.get_session()
            try:
                # Find chunks containing keywords
                matching_chunks = []
                for keyword in keywords:
                    chunks = session.query(TextChunk).filter(
                        and_(
                            TextChunk.video_id == video_id,
                            TextChunk.chunk_text.ilike(f'%{keyword}%')
                        )
                    ).all()
                    matching_chunks.extend(chunks)
                
                # Remove duplicates and sort by timestamp
                unique_chunks = list({chunk.id: chunk for chunk in matching_chunks}.values())
                unique_chunks.sort(key=lambda x: x.start_time)
                
                # Get temporal content for each match
                results = []
                for chunk in unique_chunks:
                    # Use the middle of the chunk as the target timestamp
                    target_timestamp = (chunk.start_time + chunk.end_time) / 2
                    
                    content = self.retrieve_by_timestamp(
                        video_id, target_timestamp, context_seconds
                    )
                    
                    # Add keyword match information
                    content.keyword_matches = [kw for kw in keywords if kw.lower() in chunk.chunk_text.lower()]
                    
                    results.append(content)
                
                self.logger.info(f"Found {len(results)} temporal contexts for keywords: {keywords}")
                return results
                
            finally:
                session.close()
                
        except Exception as e:
            self.logger.error(f"Failed to find content around keywords: {str(e)}")
            return []

    def _find_actual_image_path(self, video_id: str, timestamp: float) -> Optional[str]:
        """
        Find the actual image file path for a given video and timestamp
        
        Args:
            video_id: Video identifier
            timestamp: Timestamp in seconds
            
        Returns:
            Path to the actual image file if found, None otherwise
        """
        import glob
        
        # Common patterns for frame files
        patterns = [
            f"{self.output_dir}/{video_id}_frames/frame_*_t{timestamp}s.jpg",
            f"{self.output_dir}/{video_id}_frames/frame_*_t{int(timestamp)}s.jpg",
            f"api_backups/{video_id}/frame_*_t{timestamp}s.jpg",
            f"downloads/{video_id}_frames/frame_*_t{timestamp}s.jpg",
        ]
        
        # Try exact timestamp match first
        for pattern in patterns:
            matches = glob.glob(pattern)
            if matches:
                return matches[0]  # Return first match
        
        # Try approximate timestamp match (±1 second)
        for offset in [0, 1, -1, 2, -2]:
            test_time = timestamp + offset
            for pattern_template in [
                f"{self.output_dir}/{video_id}_frames/frame_*_t{test_time}s.jpg",
                f"{self.output_dir}/{video_id}_frames/frame_*_t{int(test_time)}s.jpg",
            ]:
                matches = glob.glob(pattern_template)
                if matches:
                    return matches[0]
        
        return None

class SemanticRetriever:
    """
    Retriever class for concept-based content retrieval using vector similarity
    
    Features:
    - Semantic search in text embeddings
    - Semantic search in image embeddings
    - Multimodal search combining text and images
    - Result reranking by relevance
    - Format results for LLM consumption
    """
    
    def __init__(self, 
                 sql_db: Database, 
                 vector_db: Optional[Any] = None,
                 log_level: str = None,
                 output_dir: str = None):
        """
        Initialize the semantic retriever
        
        Args:
            sql_db (Database): SQL database connection
            vector_db (Optional[Any]): Vector database connection
            log_level (str): Logging level (defaults to config)
            output_dir (str): Directory for processed videos (defaults to config)
        """
        # Load configuration
        self.config = Config()
        
        # Set parameters with config fallbacks
        log_level = log_level or self.config.get('logging.level', 'INFO')
        self.output_dir = output_dir or self.config.get('processing.output_dir', 'processed_videos')
        
        self.sql_db = sql_db
        self.vector_db = vector_db
        
        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.SemanticRetriever")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        # Check if vector database is available
        if not self.vector_db:
            self.logger.warning(" No vector database provided, semantic search will be limited")
        
        self.logger.info(" SemanticRetriever initialized")
    
    def retrieve_semantic_text(self, 
                              video_id: str, 
                              query_text: str, 
                              top_k: int = 5,
                              similarity_threshold: float = -0.5) -> List[Dict[str, Any]]:
        """
        Perform semantic search in text embeddings
        
        Args:
            video_id (str): Video identifier
            query_text (str): Query text for semantic search
            top_k (int): Number of top results to return
            similarity_threshold (float): Minimum similarity score
            
        Returns:
            List[Dict[str, Any]]: Ranked text search results
        """
        try:
            self.logger.info(f" Semantic text search: '{query_text}' (top_k={top_k})")
            
            if not self.vector_db:
                self.logger.error("No vector database available for semantic search")
                return []
            
            # Perform vector search
            vector_results = self.vector_db.query_text_embeddings(
                query_text=query_text,
                n_results=top_k * 3,  # Get more results for filtering by type
                where={"video_id": video_id}
            )
            
            if not vector_results or not vector_results.get('documents'):
                self.logger.info("No vector search results found")
                return []
            
            # Process results and separate by content type
            speech_results = []
            visual_results = []
            
            # The vector_db.query_text_embeddings already extracts the [0] index, so we get lists directly
            documents = vector_results.get('documents', [])
            distances = vector_results.get('distances', [])
            metadatas = vector_results.get('metadatas', [])
            
            # Ensure all are lists and have the same length
            if not isinstance(documents, list):
                documents = [documents] if documents is not None else []
            if not isinstance(distances, list):
                distances = [distances] if distances is not None else []
            if not isinstance(metadatas, list):
                metadatas = [metadatas] if metadatas is not None else []
            
            min_length = min(len(documents), len(distances), len(metadatas))
            documents = documents[:min_length]
            distances = distances[:min_length]
            metadatas = metadatas[:min_length]
            
            for i, (doc, distance, metadata) in enumerate(zip(documents, distances, metadatas)):
                # Convert distance to similarity score (assuming cosine distance)
                similarity_score = 1 - distance if distance is not None else 0.0
                
                if similarity_score >= similarity_threshold:
                    # Get additional chunk information from SQL database
                    chunk_data = self._enrich_text_result(metadata, similarity_score)
                    if chunk_data:
                        # Always use the document content from vector search as it's more reliable
                        chunk_data['chunk_text'] = doc
                        
                        chunk_data.update({
                            'search_rank': i + 1,
                            'similarity_score': similarity_score,
                            'query_text': query_text,
                            'matched_text': doc[:200] + '...' if len(doc) > 200 else doc,
                            'content_type': metadata.get('type', 'unknown')
                        })
                        
                        # Separate by content type
                        if doc.startswith('Visual content:') or metadata.get('type') == 'visual':
                            visual_results.append(chunk_data)
                        else:
                            speech_results.append(chunk_data)
                    else:
                        # If no SQL enrichment available, create result from vector data only
                        chunk_data = {
                            'chunk_text': doc,
                            'start_time': metadata.get('start_time', 0),
                            'end_time': metadata.get('end_time', 0),
                            'video_id': metadata.get('video_id'),
                            'chunk_index': metadata.get('chunk_index'),
                            'search_rank': i + 1,
                            'similarity_score': similarity_score,
                            'query_text': query_text,
                            'matched_text': doc[:200] + '...' if len(doc) > 200 else doc,
                            'content_type': metadata.get('type', 'unknown')
                        }
                        
                        # Separate by content type
                        if doc.startswith('Visual content:') or metadata.get('type') == 'visual':
                            visual_results.append(chunk_data)
                        else:
                            speech_results.append(chunk_data)
            
            # Sort each category by similarity score
            speech_results.sort(key=lambda x: x['similarity_score'], reverse=True)
            visual_results.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            # Take top 3 from each category, prioritizing speech content
            target_speech = min(3, top_k)  # Target 3 speech items
            target_visual = min(3, max(0, top_k - len(speech_results[:target_speech])))  # Fill remaining with visual
            
            selected_speech = speech_results[:target_speech]
            selected_visual = visual_results[:target_visual]
            
            # Combine results, prioritizing speech content
            text_results = selected_speech + selected_visual
            
            # If we don't have enough content, expand the search
            if len(text_results) < top_k and len(speech_results) + len(visual_results) < top_k:
                # Take more from the larger category
                remaining_needed = top_k - len(text_results)
                if len(speech_results) > len(selected_speech):
                    additional_speech = speech_results[len(selected_speech):len(selected_speech) + remaining_needed]
                    text_results.extend(additional_speech)
                elif len(visual_results) > len(selected_visual):
                    additional_visual = visual_results[len(selected_visual):len(selected_visual) + remaining_needed]
                    text_results.extend(additional_visual)
            
            self.logger.info(f" Found {len(text_results)} relevant text results")
            return text_results
            
        except Exception as e:
            self.logger.error(f" Failed semantic text search: {str(e)}")
            return []
    
    def retrieve_semantic_images(self, 
                                video_id: str, 
                                query_text: str, 
                                top_k: int = 5,
                                similarity_threshold: float = -0.5) -> List[Dict[str, Any]]:
        """
        Perform semantic search in image embeddings
        Note: This method currently requires the vector database to support text-to-image search
        
        Args:
            video_id (str): Video identifier
            query_text (str): Query text for semantic search
            top_k (int): Number of top results to return
            similarity_threshold (float): Minimum similarity score
            
        Returns:
            List[Dict[str, Any]]: Ranked image search results
        """
        try:
            self.logger.info(f"🖼 Semantic image search: '{query_text}' (top_k={top_k})")
            
            if not self.vector_db:
                self.logger.error("No vector database available for semantic search")
                return []
            
            # Check if VectorDB supports text-to-image search
            if not hasattr(self.vector_db, 'query_image_embeddings_by_text'):
                self.logger.warning("Text-to-image search not supported by current VectorDB implementation")
                return []
            
            # Perform vector search in image embeddings using text query
            vector_results = self.vector_db.query_image_embeddings_by_text(
                query_text=query_text,
                n_results=top_k * 2,  # Get more results for filtering
                where={"video_id": video_id}
            )
            
            if not vector_results or not vector_results.get('metadatas'):
                self.logger.info("No image vector search results found")
                return []
            
            # Process results
            image_results = []
            distances = vector_results['distances'][0] if vector_results.get('distances') else []
            metadatas = vector_results['metadatas'][0] if vector_results.get('metadatas') else []
            
            for i, (distance, metadata) in enumerate(zip(distances, metadatas)):
                # Convert distance to similarity score
                similarity_score = 1 - distance if distance is not None else 0.0
                
                if similarity_score >= similarity_threshold:
                    # Get additional frame information from SQL database
                    frame_data = self._enrich_image_result(metadata, similarity_score)
                    if frame_data:
                        frame_data.update({
                            'search_rank': i + 1,
                            'similarity_score': similarity_score,
                            'query_text': query_text
                        })
                        image_results.append(frame_data)
            
            # Sort by similarity score
            image_results.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            # Limit to top_k results
            image_results = image_results[:top_k]
            
            self.logger.info(f" Found {len(image_results)} relevant image results")
            return image_results
            
        except Exception as e:
            self.logger.error(f" Failed semantic image search: {str(e)}")
            return []
    
    def retrieve_multimodal(self, 
                           video_id: str, 
                           query_text: str, 
                           text_k: int = 3, 
                           image_k: int = 2,
                           combine_threshold: float = 0.6) -> SemanticContent:
        """
        Perform multimodal search combining text and image results
        
        Args:
            video_id (str): Video identifier
            query_text (str): Query text for semantic search
            text_k (int): Number of top text results
            image_k (int): Number of top image results
            combine_threshold (float): Minimum score for combination
            
        Returns:
            SemanticContent: Combined multimodal search results
        """
        try:
            self.logger.info(f"Multimodal search: '{query_text}' (text_k={text_k}, image_k={image_k})")
            
            # Perform text and image searches with adjusted similarity thresholds
            text_results = self.retrieve_semantic_text(video_id, query_text, text_k, similarity_threshold=-0.5)
            image_results = self.retrieve_semantic_images(video_id, query_text, image_k, similarity_threshold=-0.5)
            
            # Rerank combined results
            reranked_text = self._rerank_results(query_text, text_results)
            reranked_images = self._rerank_results(query_text, image_results)
            
            # Calculate combined score
            text_scores = [r['similarity_score'] for r in reranked_text]
            image_scores = [r['similarity_score'] for r in reranked_images]
            
            avg_text_score = sum(text_scores) / len(text_scores) if text_scores else 0.0
            avg_image_score = sum(image_scores) / len(image_scores) if image_scores else 0.0
            combined_score = (avg_text_score + avg_image_score) / 2
            
            # Build search metadata
            search_metadata = {
                'text_results_count': len(reranked_text),
                'image_results_count': len(reranked_images),
                'avg_text_score': avg_text_score,
                'avg_image_score': avg_image_score,
                'search_timestamp': datetime.now().isoformat(),
                'video_id': video_id
            }
            
            self.logger.info(f" Multimodal search completed: {len(reranked_text)} text + {len(reranked_images)} images")
            
            return SemanticContent(
                text_results=reranked_text,
                image_results=reranked_images,
                query_text=query_text,
                search_metadata=search_metadata,
                combined_score=combined_score
            )
            
        except Exception as e:
            self.logger.error(f" Failed multimodal search: {str(e)}")
            return SemanticContent(
                text_results=[],
                image_results=[],
                query_text=query_text,
                search_metadata={'error': str(e)},
                combined_score=0.0
            )
    
    def _rerank_results(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank results by relevance score
        
        Args:
            query (str): Original query text
            results (List[Dict]): Search results to rerank
            
        Returns:
            List[Dict[str, Any]]: Reranked results
        """
        try:
            if not results:
                return results
            
            # Simple reranking based on text similarity and temporal factors
            query_words = set(query.lower().split())
            
            for result in results:
                # Base score from similarity
                base_score = result.get('similarity_score', 0.0)
                
                # Text overlap bonus (for text results)
                text_bonus = 0.0
                if 'matched_text' in result:
                    text_words = set(result['matched_text'].lower().split())
                    overlap = len(query_words.intersection(text_words))
                    text_bonus = (overlap / len(query_words)) * 0.1 if query_words else 0.0
                
                # Temporal relevance bonus (prefer recent or central content)
                temporal_bonus = 0.0
                if 'timestamp' in result:
                    # Simple temporal weighting - could be enhanced based on video analysis
                    temporal_bonus = 0.05
                
                # Calculate final relevance score
                relevance_score = base_score + text_bonus + temporal_bonus
                result['relevance_score'] = min(1.0, relevance_score)  # Cap at 1.0
            
            # Sort by relevance score
            reranked = sorted(results, key=lambda x: x.get('relevance_score', 0.0), reverse=True)
            
            self.logger.debug(f"Reranked {len(results)} results")
            return reranked
            
        except Exception as e:
            self.logger.error(f"Failed to rerank results: {str(e)}")
            return results
    
    def format_semantic_context(self, 
                               text_results: List[Dict[str, Any]], 
                               image_results: List[Dict[str, Any]],
                               include_scores: bool = True) -> Dict[str, Any]:
        """
        Format semantic search results for LLM consumption
        
        Args:
            text_results (List[Dict]): Text search results
            image_results (List[Dict]): Image search results
            include_scores (bool): Whether to include similarity scores
            
        Returns:
            Dict[str, Any]: Formatted context for LLM
        """
        try:
            # Build semantic content summary
            formatted_context = {
                'semantic_content': {
                    'text_matches': [],
                    'image_matches': [],
                    'summary': {
                        'total_text_results': len(text_results),
                        'total_image_results': len(image_results),
                        'combined_relevance': 0.0
                    }
                }
            }
            
            # Process text results
            text_content_parts = []
            for i, result in enumerate(text_results):
                timestamp_str = self._format_timestamp(result.get('start_time', 0))
                
                match_info = {
                    'rank': i + 1,
                    'timestamp': timestamp_str,
                    'content': result.get('matched_text', result.get('chunk_text', '')),
                    'chunk_index': result.get('chunk_index', -1)
                }
                
                if include_scores:
                    match_info['similarity_score'] = f"{result.get('similarity_score', 0.0):.3f}"
                    match_info['relevance_score'] = f"{result.get('relevance_score', 0.0):.3f}"
                
                formatted_context['semantic_content']['text_matches'].append(match_info)
                
                # Build text content for LLM
                score_info = f" (score: {result.get('relevance_score', 0.0):.2f})" if include_scores else ""
                text_content_parts.append(f"[{timestamp_str}]{score_info} {match_info['content']}")
            
            # Process image results
            image_references = []
            for i, result in enumerate(image_results):
                timestamp_str = self._format_timestamp(result.get('timestamp', 0))
                
                match_info = {
                    'rank': i + 1,
                    'timestamp': timestamp_str,
                    'file_path': result.get('file_path', ''),
                    'exists': result.get('exists', False)
                }
                
                if include_scores:
                    match_info['similarity_score'] = f"{result.get('similarity_score', 0.0):.3f}"
                    match_info['relevance_score'] = f"{result.get('relevance_score', 0.0):.3f}"
                
                formatted_context['semantic_content']['image_matches'].append(match_info)
                
                # Build image references for LLM
                score_info = f" (score: {result.get('relevance_score', 0.0):.2f})" if include_scores else ""
                if match_info['exists']:
                    image_references.append(f"[{timestamp_str}]{score_info} Frame: {match_info['file_path']}")
            
            # Calculate combined relevance
            all_scores = []
            all_scores.extend([r.get('relevance_score', r.get('similarity_score', 0.0)) for r in text_results])
            all_scores.extend([r.get('relevance_score', r.get('similarity_score', 0.0)) for r in image_results])
            
            if all_scores:
                formatted_context['semantic_content']['summary']['combined_relevance'] = sum(all_scores) / len(all_scores)
            
            # Create LLM context
            formatted_context['llm_context'] = {
                'text_content': '\n\n'.join(text_content_parts),
                'image_references': '\n'.join(image_references),
                'context_summary': f"Found {len(text_results)} relevant text segments and {len(image_results)} visual frames based on semantic similarity."
            }
            
            if include_scores:
                avg_relevance = formatted_context['semantic_content']['summary']['combined_relevance']
                formatted_context['llm_context']['context_summary'] += f" Average relevance: {avg_relevance:.2f}"
            
            return formatted_context
            
        except Exception as e:
            self.logger.error(f"Failed to format semantic context: {str(e)}")
            return {
                'semantic_content': {'text_matches': [], 'image_matches': [], 'summary': {}},
                'llm_context': {'text_content': '', 'image_references': '', 'context_summary': 'Error formatting semantic results'}
            }
    
    def _enrich_text_result(self, metadata: Dict[str, Any], similarity_score: float) -> Optional[Dict[str, Any]]:
        """Get additional text chunk information from SQL database"""
        try:
            chunk_id = metadata.get('chunk_id')
            
            # Handle text chunks from SQL database by ID
            if chunk_id:
                session = self.sql_db.get_session()
                try:
                    chunk = session.query(TextChunk).filter_by(id=chunk_id).first()
                    if chunk:
                        return {
                            'id': chunk.id,
                            'chunk_index': chunk.chunk_index,
                            'chunk_text': chunk.chunk_text,
                            'start_time': chunk.start_time,
                            'end_time': chunk.end_time,
                            'duration': chunk.end_time - chunk.start_time,
                            'video_id': chunk.video_id,
                            'created_at': chunk.created_at.isoformat() if chunk.created_at else None
                        }
                finally:
                    session.close()
            
            # Handle text chunks by video_id and chunk_index (for newly embedded chunks)
            elif metadata.get('type') == 'transcription' and 'chunk_index' in metadata:
                video_id = metadata.get('video_id')
                chunk_index = metadata.get('chunk_index')
                
                if video_id is not None and chunk_index is not None:
                    session = self.sql_db.get_session()
                    try:
                        chunk = session.query(TextChunk).filter_by(
                            video_id=video_id, 
                            chunk_index=chunk_index
                        ).first()
                        if chunk:
                            return {
                                'id': chunk.id,
                                'chunk_index': chunk.chunk_index,
                                'chunk_text': chunk.chunk_text,
                                'start_time': chunk.start_time,
                                'end_time': chunk.end_time,
                                'duration': chunk.end_time - chunk.start_time,
                                'video_id': chunk.video_id,
                                'created_at': chunk.created_at.isoformat() if chunk.created_at else None
                            }
                    finally:
                        session.close()

            # Handle visual content that doesn't have chunk_id
            elif metadata.get('type') == 'visual' or 'timestamp' in metadata:
                return {
                    'id': f"visual_{metadata.get('video_id', '')}_{metadata.get('timestamp', 0)}",
                    'chunk_index': None,
                    'chunk_text': None,  # Will be filled by the document content
                    'start_time': metadata.get('timestamp', 0),
                    'end_time': metadata.get('timestamp', 0),
                    'duration': 0,
                    'video_id': metadata.get('video_id'),
                    'content_type': metadata.get('content_type', 'visual'),
                    'frame_path': metadata.get('frame_path'),
                    'timestamp': metadata.get('timestamp'),
                    'created_at': None
                }
            
            # Handle transcription content without chunk_id (direct from embeddings)
            elif metadata.get('type') == 'transcription':
                chunk_index = metadata.get('chunk_index', 0)
                start_time = metadata.get('start_time', 0)
                end_time = metadata.get('end_time', 0)
                return {
                    'id': f"text_{metadata.get('video_id', '')}_{chunk_index}",
                    'chunk_index': chunk_index,
                    'chunk_text': None,  # Will be filled by the document content
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'video_id': metadata.get('video_id'),
                    'content_type': 'transcription',
                    'created_at': None
                }
            
            return None
        except Exception as e:
            self.logger.error(f"Failed to enrich text result: {str(e)}")
            return None
    
    def _enrich_image_result(self, metadata: Dict[str, Any], similarity_score: float) -> Optional[Dict[str, Any]]:
        """Get additional frame information from SQL database"""
        try:
            frame_id = metadata.get('frame_id')
            if not frame_id:
                return None
            
            session = self.sql_db.get_session()
            try:
                frame = session.query(Frame).filter_by(id=frame_id).first()
                if frame:
                    return {
                        'id': frame.id,
                        'file_path': frame.file_path,
                        'timestamp': frame.timestamp,
                        'chunk_id': frame.chunk_id,
                        'video_id': frame.video_id,
                        'exists': os.path.exists(frame.file_path) if frame.file_path else False,
                        'created_at': frame.created_at.isoformat() if frame.created_at else None
                    }
                return None
            finally:
                session.close()
        except Exception as e:
            self.logger.error(f"Failed to enrich image result: {str(e)}")
            return None
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as MM:SS"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def get_semantic_statistics(self, video_id: str) -> Dict[str, Any]:
        """
        Get semantic search statistics for a video
        
        Args:
            video_id (str): Video identifier
            
        Returns:
            Dict[str, Any]: Semantic search statistics
        """
        try:
            if not self.vector_db:
                return {'error': 'No vector database available'}
            
            # Get embedding statistics from vector database
            text_count = 0
            image_count = 0
            
            try:
                # Count text embeddings
                text_results = self.vector_db.query_text_embeddings(
                    query_text="test",
                    n_results=1,
                    where={"video_id": video_id}
                )
                if text_results and text_results.get('documents'):
                    text_count = len(text_results['documents'][0]) if text_results['documents'] else 0
            except:
                pass
            
            try:
                # Count image embeddings  
                image_results = self.vector_db.query_image_embeddings(
                    query_text="test",
                    n_results=1,
                    where={"video_id": video_id}
                )
                if image_results and image_results.get('metadatas'):
                    image_count = len(image_results['metadatas'][0]) if image_results['metadatas'] else 0
            except:
                pass
            
            return {
                'text_embeddings': text_count,
                'image_embeddings': image_count,
                'total_embeddings': text_count + image_count,
                'semantic_search_ready': text_count > 0 or image_count > 0
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get semantic statistics: {str(e)}")
            return {'error': str(e)}


class ComprehensiveRetriever:
    """
    Retriever class for full video summary and overview requests
    
    Features:
    - Sample content evenly across video timeline
    - Get representative chunks and frames
    - Provide complete video overview
    - Include video metadata and statistics
    - Format comprehensive context for LLM
    """
    
    def __init__(self, 
                 sql_db: Database, 
                 vector_db: Optional[Any] = None,
                 log_level: str = None,
                 output_dir: str = None):
        """
        Initialize the comprehensive retriever
        
        Args:
            sql_db (Database): SQL database connection
            vector_db (Optional[Any]): Vector database connection (for future use)
            log_level (str): Logging level (defaults to config)
            output_dir (str): Directory for processed videos (defaults to config)
        """
        # Load configuration
        self.config = Config()
        
        # Set parameters with config fallbacks
        log_level = log_level or self.config.get('logging.level', 'INFO')
        self.output_dir = output_dir or self.config.get('processing.output_dir', 'processed_videos')
        
        self.sql_db = sql_db
        self.vector_db = vector_db
        
        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.ComprehensiveRetriever")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        self.logger.info("📋 ComprehensiveRetriever initialized")
    
    def retrieve_video_overview(self, 
                               video_id: str, 
                               max_chunks: int = 10, 
                               max_frames: int = 8) -> Dict[str, Any]:
        """
        Get a comprehensive overview of the entire video
        
        Args:
            video_id (str): Video identifier
            max_chunks (int): Maximum number of text chunks to include
            max_frames (int): Maximum number of frames to include
            
        Returns:
            Dict[str, Any]: Comprehensive video overview
        """
        try:
            self.logger.info(f"Retrieving comprehensive overview for video: {video_id}")
            
            # Get video metadata
            metadata = self._get_video_metadata(video_id)
            if not metadata:
                self.logger.error(f"Video metadata not found for: {video_id}")
                return {
                    'success': False,
                    'error': f"Video not found: {video_id}"
                }
            
            # Get all chunks and frames for the video
            all_chunks = self._get_all_chunks(video_id)
            all_frames = self._get_all_frames(video_id)
            
            self.logger.info(f"Found {len(all_chunks)} chunks and {len(all_frames)} frames")
            
            # Sample content evenly across timeline
            sampled_chunks = self._sample_chunks_evenly(all_chunks, max_chunks)
            sampled_frames = self._sample_frames_evenly(all_frames, max_frames)
            
            # Format comprehensive context
            formatted_context = self.format_comprehensive_context(
                metadata, sampled_chunks, sampled_frames
            )
            
            # Calculate coverage statistics
            total_duration = metadata.get('duration', 0)
            chunk_coverage = self._calculate_coverage(sampled_chunks, total_duration)
            frame_coverage = self._calculate_coverage(sampled_frames, total_duration)
            
            overview = {
                'success': True,
                'video_id': video_id,
                'metadata': metadata,
                'sampled_chunks': sampled_chunks,
                'sampled_frames': sampled_frames,
                'formatted_context': formatted_context,
                'statistics': {
                    'total_chunks': len(all_chunks),
                    'sampled_chunks': len(sampled_chunks),
                    'total_frames': len(all_frames),
                    'sampled_frames': len(sampled_frames),
                    'chunk_coverage_percent': chunk_coverage,
                    'frame_coverage_percent': frame_coverage,
                    'video_duration': total_duration
                }
            }
            
            self.logger.info(f" Overview generated: {len(sampled_chunks)} chunks, {len(sampled_frames)} frames")
            return overview
            
        except Exception as e:
            self.logger.error(f" Failed to retrieve video overview: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _sample_chunks_evenly(self, chunks: List[Dict[str, Any]], max_count: int) -> List[Dict[str, Any]]:
        """
        Sample text chunks evenly across the video timeline
        
        Args:
            chunks (List[Dict]): All available chunks
            max_count (int): Maximum number of chunks to sample
            
        Returns:
            List[Dict[str, Any]]: Evenly sampled chunks
        """
        try:
            if not chunks:
                return []
            
            if len(chunks) <= max_count:
                return sorted(chunks, key=lambda x: x.get('start_time', 0))
            
            # Sort chunks by start time
            sorted_chunks = sorted(chunks, key=lambda x: x.get('start_time', 0))
            
            # Calculate sampling interval
            total_chunks = len(sorted_chunks)
            step = total_chunks / max_count
            
            # Sample chunks evenly
            sampled_chunks = []
            for i in range(max_count):
                index = int(i * step)
                if index < total_chunks:
                    sampled_chunks.append(sorted_chunks[index])
            
            self.logger.info(f"Sampled {len(sampled_chunks)} chunks from {total_chunks} total")
            return sampled_chunks
            
        except Exception as e:
            self.logger.error(f" Failed to sample chunks: {str(e)}")
            return chunks[:max_count] if chunks else []
    
    def _sample_frames_evenly(self, frames: List[Dict[str, Any]], max_count: int) -> List[Dict[str, Any]]:
        """
        Sample frames evenly across the video timeline
        
        Args:
            frames (List[Dict]): All available frames
            max_count (int): Maximum number of frames to sample
            
        Returns:
            List[Dict[str, Any]]: Evenly sampled frames
        """
        try:
            if not frames:
                return []
            
            if len(frames) <= max_count:
                return sorted(frames, key=lambda x: x.get('timestamp', 0))
            
            # Sort frames by timestamp
            sorted_frames = sorted(frames, key=lambda x: x.get('timestamp', 0))
            
            # Calculate sampling interval
            total_frames = len(sorted_frames)
            step = total_frames / max_count
            
            # Sample frames evenly
            sampled_frames = []
            for i in range(max_count):
                index = int(i * step)
                if index < total_frames:
                    sampled_frames.append(sorted_frames[index])
            
            self.logger.info(f"Sampled {len(sampled_frames)} frames from {total_frames} total")
            return sampled_frames
            
        except Exception as e:
            self.logger.error(f" Failed to sample frames: {str(e)}")
            return frames[:max_count] if frames else []
    
    def _get_video_metadata(self, video_id: str) -> Optional[Dict[str, Any]]:
        """
        Get video metadata from SQL database
        
        Args:
            video_id (str): Video identifier
            
        Returns:
            Optional[Dict[str, Any]]: Video metadata or None if not found
        """
        try:
            with self.sql_db.get_session() as session:
                video = session.query(Video).filter_by(video_id=video_id).first()
                
                if video:
                    metadata = {
                        'video_id': video.video_id,
                        'title': getattr(video, 'title', 'Unknown Title'),
                        'duration': getattr(video, 'duration', 0),
                        'description': getattr(video, 'description', 'No description available'),
                        'channel': getattr(video, 'channel', 'Unknown Channel'),
                        'upload_date': getattr(video, 'upload_date', 'Unknown'),
                        'view_count': getattr(video, 'view_count', 'Unknown'),
                        'thumbnail_path': getattr(video, 'thumbnail_path', None),
                        'video_path': getattr(video, 'video_path', None),
                        'audio_path': getattr(video, 'audio_path', None),
                        'transcription_path': getattr(video, 'transcription_path', None),
                        'file_path': getattr(video, 'file_path', None),
                        'created_at': video.created_at.isoformat() if getattr(video, 'created_at', None) else None
                    }
                    
                    self.logger.info(f"Retrieved metadata for video: {metadata['title']}")
                    return metadata
                else:
                    self.logger.warning(f"Video not found: {video_id}")
                    return None
                    
        except Exception as e:
            self.logger.error(f" Failed to get video metadata: {str(e)}")
            return None
    
    def _get_all_chunks(self, video_id: str) -> List[Dict[str, Any]]:
        """
        Get all text chunks for a video
        
        Args:
            video_id (str): Video identifier
            
        Returns:
            List[Dict[str, Any]]: All text chunks
        """
        try:
            with self.sql_db.get_session() as session:
                chunks = session.query(TextChunk).filter_by(video_id=video_id).all()
                
                chunk_list = []
                for chunk in chunks:
                    # Calculate duration and word count
                    duration = chunk.end_time - chunk.start_time if chunk.end_time and chunk.start_time else 0
                    word_count = len(chunk.chunk_text.split()) if chunk.chunk_text else 0
                    
                    chunk_data = {
                        'chunk_id': chunk.id,
                        'video_id': chunk.video_id,
                        'chunk_index': chunk.chunk_index,
                        'text_content': chunk.chunk_text,
                        'start_time': chunk.start_time,
                        'end_time': chunk.end_time,
                        'duration': duration,
                        'word_count': word_count,
                        'created_at': chunk.created_at.isoformat() if chunk.created_at else None
                    }
                    chunk_list.append(chunk_data)
                
                return chunk_list
                
        except Exception as e:
            self.logger.error(f" Failed to get chunks: {str(e)}")
            return []
    
    def _get_all_frames(self, video_id: str) -> List[Dict[str, Any]]:
        """
        Get all frames for a video
        
        Args:
            video_id (str): Video identifier
            
        Returns:
            List[Dict[str, Any]]: All frames
        """
        try:
            with self.sql_db.get_session() as session:
                frames = session.query(Frame).filter_by(video_id=video_id).all()
                
                frame_list = []
                for frame in frames:
                    frame_data = {
                        'frame_id': frame.id,
                        'video_id': frame.video_id,
                        'timestamp': frame.timestamp,
                        'frame_path': frame.file_path,
                        'chunk_id': frame.chunk_id,
                        'created_at': frame.created_at.isoformat() if frame.created_at else None
                    }
                    frame_list.append(frame_data)
                
                return frame_list
                
        except Exception as e:
            self.logger.error(f" Failed to get frames: {str(e)}")
            return []
    
    def _calculate_coverage(self, sampled_content: List[Dict[str, Any]], total_duration: float) -> float:
        """
        Calculate what percentage of the video timeline is covered by sampled content
        
        Args:
            sampled_content (List[Dict]): Sampled chunks or frames
            total_duration (float): Total video duration in seconds
            
        Returns:
            float: Coverage percentage (0-100)
        """
        try:
            if not sampled_content or total_duration <= 0:
                return 0.0
            
            # For chunks, use duration; for frames, use point coverage
            if sampled_content and 'duration' in sampled_content[0]:
                # Text chunks - sum up durations
                total_covered = sum(item.get('duration', 0) for item in sampled_content)
            else:
                # Frames - estimate coverage based on number and distribution
                # Assume each frame represents ~5 seconds of coverage
                total_covered = len(sampled_content) * 5
            
            coverage_percent = min((total_covered / total_duration) * 100, 100.0)
            return round(coverage_percent, 2)
            
        except Exception as e:
            self.logger.error(f" Failed to calculate coverage: {str(e)}")
            return 0.0
    
    def format_comprehensive_context(self, 
                                   metadata: Dict[str, Any], 
                                   chunks: List[Dict[str, Any]], 
                                   frames: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Format comprehensive video context for LLM consumption
        
        Args:
            metadata (Dict): Video metadata
            chunks (List[Dict]): Sampled text chunks
            frames (List[Dict]): Sampled frames
            
        Returns:
            Dict[str, Any]: Formatted comprehensive context
        """
        try:
            # Format video overview
            overview = f"""
VIDEO OVERVIEW: {metadata.get('title', 'Unknown Title')}
Duration: {self._format_duration(metadata.get('duration', 0))}
Channel: {metadata.get('channel', 'Unknown')}
Description: {metadata.get('description', 'No description available')[:200]}...

"""
            
            # Format text content timeline
            text_content = "TEXT CONTENT TIMELINE:\n"
            for i, chunk in enumerate(chunks, 1):
                start_time = self._format_time(chunk.get('start_time', 0))
                end_time = self._format_time(chunk.get('end_time', 0))
                content = chunk.get('text_content', '').strip()
                
                text_content += f"""
[{i}] {start_time} - {end_time}:
{content[:300]}{'...' if len(content) > 300 else ''}

"""
            
            # Format visual content timeline
            visual_content = "VISUAL CONTENT TIMELINE:\n"
            for i, frame in enumerate(frames, 1):
                timestamp = self._format_time(frame.get('timestamp', 0))
                frame_path = frame.get('frame_path', 'N/A')
                
                visual_content += f"[{i}] {timestamp}: {frame_path}\n"
            
            # Create statistics summary
            stats_summary = f"""
CONTENT STATISTICS:
- Total chunks sampled: {len(chunks)}
- Total frames sampled: {len(frames)}
- Video duration: {self._format_duration(metadata.get('duration', 0))}
- Upload date: {metadata.get('upload_date', 'Unknown')}
- View count: {metadata.get('view_count', 'Unknown')}
"""
            
            return {
                'overview': overview,
                'text_content': text_content,
                'visual_content': visual_content,
                'statistics': stats_summary,
                'llm_context': {
                    'full_summary': f"{overview}\n{text_content}\n{visual_content}\n{stats_summary}",
                    'structured_content': {
                        'metadata': metadata,
                        'chunks': chunks,
                        'frames': frames
                    }
                },
                'format_timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f" Failed to format comprehensive context: {str(e)}")
            return {
                'overview': "Error formatting video overview",
                'text_content': "Error formatting text content", 
                'visual_content': "Error formatting visual content",
                'statistics': "Error formatting statistics",
                'llm_context': {
                    'full_summary': "Error generating comprehensive summary",
                    'structured_content': {}
                },
                'error': str(e)
            }
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds into MM:SS or HH:MM:SS format"""
        try:
            seconds = int(seconds)
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            secs = seconds % 60
            
            if hours > 0:
                return f"{hours:02d}:{minutes:02d}:{secs:02d}"
            else:
                return f"{minutes:02d}:{secs:02d}"
                
        except Exception:
            return "00:00"
    
    def _format_duration(self, seconds: float) -> str:
        """Format duration with units"""
        try:
            seconds = int(seconds)
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            secs = seconds % 60
            
            if hours > 0:
                return f"{hours}h {minutes}m {secs}s"
            elif minutes > 0:
                return f"{minutes}m {secs}s"
            else:
                return f"{secs}s"
                
        except Exception:
            return "0s"


# Example usage and testing - COMMENTED OUT FOR PRODUCTION USE
# This module should be imported and used via process_video.py or Q_and_A.py  
if __name__ == "__main__":
    print("This module should be imported and used via process_video.py or Q_and_A.py")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # print("Retriever Classes Test")
    # print("=" * 50)
    # 
    # # This would require a database with processed video data
    # # Example usage:
    # print("Example usage:")
    # print("from retriever import TemporalRetriever, SemanticRetriever, ComprehensiveRetriever")
    # print("from database_models import Database")
    # print("from vector_database import VectorDB")
    # print("from config import Config")
    # print("")
    # print("# Initialize with configuration")
    # print("config = Config()")
    # print("db = Database(config.get('database.sql.path', 'video_rag.db'))")
    # print("vector_db = VectorDB(config.get('database.vector.path', 'chroma_db'))")
    # print("temporal_retriever = TemporalRetriever(db)")
    # print("semantic_retriever = SemanticRetriever(db, vector_db)")
    # print("comprehensive_retriever = ComprehensiveRetriever(db, vector_db)")
    # print("")
    # print("# Temporal retrieval")
    # print("content = temporal_retriever.retrieve_by_timestamp('VIDEO_ID', 120.0, 30)")
    # print("formatted = temporal_retriever.format_temporal_context(content.chunks, content.frames)")
    # print("")
    # print("# Semantic retrieval")
    # print("semantic_content = semantic_retriever.retrieve_multimodal('VIDEO_ID', 'machine learning concepts')")
    # print("formatted_semantic = semantic_retriever.format_semantic_context(")
    # print("    semantic_content.text_results, semantic_content.image_results)")
    # print("")
    # print("# Comprehensive retrieval")
    # print("overview = comprehensive_retriever.retrieve_video_overview('VIDEO_ID', max_chunks=10, max_frames=8)")
    # print("llm_context = overview['formatted_context']['llm_context']['full_summary']")
    # print("")
    # print("print('Temporal:', formatted['llm_context']['text_content'])")
    # print("print('Semantic:', formatted_semantic['llm_context']['text_content'])")
    # print("print('Comprehensive:', llm_context)")
