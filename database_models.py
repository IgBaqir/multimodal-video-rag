from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import os
from pathlib import Path

Base = declarative_base()

class Video(Base):
    """Video table model"""
    __tablename__ = 'videos'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String(50), unique=True, nullable=False, index=True)
    title = Column(String(500), nullable=False)
    duration = Column(Float, nullable=False)  # Duration in seconds
    channel = Column(String(200), nullable=True)
    upload_date = Column(String(20), nullable=True)  # Store as YYYYMMDD string
    file_path = Column(String(1000), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    text_chunks = relationship("TextChunk", back_populates="video", cascade="all, delete-orphan")
    frames = relationship("Frame", back_populates="video", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Video(id={self.id}, video_id='{self.video_id}', title='{self.title[:50]}...')>"

class TextChunk(Base):
    """Text chunks table model for transcription segments"""
    __tablename__ = 'text_chunks'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String(50), ForeignKey('videos.video_id'), nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    start_time = Column(Float, nullable=False)  # Start time in seconds
    end_time = Column(Float, nullable=False)    # End time in seconds
    chunk_index = Column(Integer, nullable=False)  # Order of chunk in video
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    video = relationship("Video", back_populates="text_chunks")
    frames = relationship("Frame", back_populates="text_chunk")
    
    def __repr__(self):
        return f"<TextChunk(id={self.id}, video_id='{self.video_id}', start={self.start_time}, end={self.end_time})>"

class Frame(Base):
    """Frames table model for extracted video frames"""
    __tablename__ = 'frames'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String(50), ForeignKey('videos.video_id'), nullable=False, index=True)
    file_path = Column(String(1000), nullable=False)
    timestamp = Column(Float, nullable=False)  # Timestamp in seconds
    chunk_id = Column(Integer, ForeignKey('text_chunks.id'), nullable=True, index=True)  # Associated text chunk
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    video = relationship("Video", back_populates="frames")
    text_chunk = relationship("TextChunk", back_populates="frames")
    
    def __repr__(self):
        return f"<Frame(id={self.id}, video_id='{self.video_id}', timestamp={self.timestamp})>"

class Database:
    """Database management class for YouTube Video RAG system"""
    
    def __init__(self, db_path: str = "youtube_rag.db"):
        """
        Initialize database connection
        
        Args:
            db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
    def create_tables(self):
        """Create all database tables"""
        try:
            Base.metadata.create_all(bind=self.engine)
            print(f"Database tables created successfully at: {self.db_path}")
            return True
        except Exception as e:
            print(f"Error creating database tables: {str(e)}")
            return False
    
    def get_session(self):
        """Get a database session"""
        return self.SessionLocal()
    
    def insert_video(self, video_data: Dict) -> Optional[int]:
        """
        Insert a video record into the database
        
        Args:
            video_data (Dict): Video information containing:
                - video_id: YouTube video ID
                - title: Video title
                - duration: Duration in seconds
                - channel: Channel name (optional)
                - upload_date: Upload date string (optional)
                - file_path: Path to downloaded video file
        
        Returns:
            Optional[int]: Database ID of inserted video, None if failed
        """
        session = self.get_session()
        try:
            # Check if video already exists
            existing_video = session.query(Video).filter(Video.video_id == video_data['video_id']).first()
            if existing_video:
                print(f"Video {video_data['video_id']} already exists in database")
                return existing_video.id
            
            video = Video(
                video_id=video_data['video_id'],
                title=video_data['title'],
                duration=video_data['duration'],
                channel=video_data.get('channel'),
                upload_date=video_data.get('upload_date'),
                file_path=video_data['file_path']
            )
            
            session.add(video)
            session.commit()
            video_id = video.id
            
            print(f"Video inserted successfully: {video_data['video_id']} (DB ID: {video_id})")
            return video_id
            
        except Exception as e:
            session.rollback()
            print(f"Error inserting video: {str(e)}")
            return None
        finally:
            session.close()
    
    def insert_chunks(self, video_id: str, transcription_data: Dict) -> bool:
        """
        Insert text chunks from transcription into the database
        
        Args:
            video_id (str): YouTube video ID
            transcription_data (Dict): Transcription data containing segments
        
        Returns:
            bool: True if successful, False otherwise
        """
        session = self.get_session()
        try:
            # Verify video exists
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if not video:
                print(f"Video {video_id} not found in database")
                return False
            
            # Clear existing chunks for this video
            session.query(TextChunk).filter(TextChunk.video_id == video_id).delete()
            
            # Insert new chunks
            segments = transcription_data.get('segments', [])
            chunks_inserted = 0
            
            for i, segment in enumerate(segments):
                chunk = TextChunk(
                    video_id=video_id,
                    chunk_text=segment['text'].strip(),
                    start_time=segment['start'],
                    end_time=segment['end'],
                    chunk_index=i
                )
                session.add(chunk)
                chunks_inserted += 1
            
            session.commit()
            print(f"Inserted {chunks_inserted} text chunks for video {video_id}")
            return True
            
        except Exception as e:
            session.rollback()
            print(f"Error inserting text chunks: {str(e)}")
            return False
        finally:
            session.close()
    
    def insert_frames(self, video_id: str, frame_paths: List[str]) -> bool:
        """
        Insert frame records into the database
        
        Args:
            video_id (str): YouTube video ID
            frame_paths (List[str]): List of frame file paths
        
        Returns:
            bool: True if successful, False otherwise
        """
        session = self.get_session()
        try:
            # Verify video exists
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if not video:
                print(f"Video {video_id} not found in database")
                return False
            
            # Clear existing frames for this video
            session.query(Frame).filter(Frame.video_id == video_id).delete()
            
            frames_inserted = 0
            
            for frame_path in frame_paths:
                # Extract timestamp from filename (format: frame_XXXX_tYYYs.jpg)
                try:
                    filename = Path(frame_path).stem
                    if '_t' in filename and 's' in filename:
                        timestamp_str = filename.split('_t')[1].replace('s', '')
                        timestamp = float(timestamp_str)
                    else:
                        print(f"Warning: Could not extract timestamp from {filename}")
                        continue
                    
                    # Find associated text chunk based on timestamp
                    chunk = session.query(TextChunk).filter(
                        TextChunk.video_id == video_id,
                        TextChunk.start_time <= timestamp,
                        TextChunk.end_time >= timestamp
                    ).first()
                    
                    chunk_id = chunk.id if chunk else None
                    
                    frame = Frame(
                        video_id=video_id,
                        file_path=frame_path,
                        timestamp=timestamp,
                        chunk_id=chunk_id
                    )
                    session.add(frame)
                    frames_inserted += 1
                    
                except (ValueError, IndexError) as e:
                    print(f"Warning: Error processing frame {frame_path}: {str(e)}")
                    continue
            
            session.commit()
            print(f"Inserted {frames_inserted} frames for video {video_id}")
            return True
            
        except Exception as e:
            session.rollback()
            print(f"Error inserting frames: {str(e)}")
            return False
        finally:
            session.close()
    
    def get_chunks_by_time_range(self, video_id: str, start_time: float, end_time: float) -> List[Dict]:
        """
        Get text chunks within a specific time range
        
        Args:
            video_id (str): YouTube video ID
            start_time (float): Start time in seconds
            end_time (float): End time in seconds
        
        Returns:
            List[Dict]: List of text chunks with their information
        """
        session = self.get_session()
        try:
            chunks = session.query(TextChunk).filter(
                TextChunk.video_id == video_id,
                TextChunk.start_time <= end_time,
                TextChunk.end_time >= start_time
            ).order_by(TextChunk.start_time).all()
            
            result = []
            for chunk in chunks:
                result.append({
                    'id': chunk.id,
                    'chunk_text': chunk.chunk_text,
                    'start_time': chunk.start_time,
                    'end_time': chunk.end_time,
                    'chunk_index': chunk.chunk_index
                })
            
            return result
            
        except Exception as e:
            print(f"Error getting chunks by time range: {str(e)}")
            return []
        finally:
            session.close()
    
    def get_frames_by_time_range(self, video_id: str, start_time: float, end_time: float) -> List[Dict]:
        """
        Get frames within a specific time range
        
        Args:
            video_id (str): YouTube video ID
            start_time (float): Start time in seconds
            end_time (float): End time in seconds
        
        Returns:
            List[Dict]: List of frames with their information
        """
        session = self.get_session()
        try:
            frames = session.query(Frame).filter(
                Frame.video_id == video_id,
                Frame.timestamp >= start_time,
                Frame.timestamp <= end_time
            ).order_by(Frame.timestamp).all()
            
            result = []
            for frame in frames:
                result.append({
                    'id': frame.id,
                    'file_path': frame.file_path,
                    'timestamp': frame.timestamp,
                    'chunk_id': frame.chunk_id
                })
            
            return result
            
        except Exception as e:
            print(f"Error getting frames by time range: {str(e)}")
            return []
        finally:
            session.close()
    
    def get_video_by_id(self, video_id: str) -> Optional[Dict]:
        """
        Get video information by video ID
        
        Args:
            video_id (str): YouTube video ID
        
        Returns:
            Optional[Dict]: Video information or None if not found
        """
        session = self.get_session()
        try:
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if video:
                return {
                    'id': video.id,
                    'video_id': video.video_id,
                    'title': video.title,
                    'duration': video.duration,
                    'channel': video.channel,
                    'upload_date': video.upload_date,
                    'file_path': video.file_path,
                    'created_at': video.created_at
                }
            return None
            
        except Exception as e:
            print(f"Error getting video by ID: {str(e)}")
            return None
        finally:
            session.close()
    
    def get_all_videos(self) -> List[Dict]:
        """
        Get all videos in the database
        
        Returns:
            List[Dict]: List of all videos
        """
        session = self.get_session()
        try:
            videos = session.query(Video).order_by(Video.created_at.desc()).all()
            result = []
            for video in videos:
                result.append({
                    'id': video.id,
                    'video_id': video.video_id,
                    'title': video.title,
                    'duration': video.duration,
                    'channel': video.channel,
                    'upload_date': video.upload_date,
                    'file_path': video.file_path,
                    'created_at': video.created_at
                })
            return result
            
        except Exception as e:
            print(f"Error getting all videos: {str(e)}")
            return []
        finally:
            session.close()
    
    def get_text_chunks_by_video(self, video_id: str) -> List[Dict]:
        """
        Get all text chunks for a specific video
        
        Args:
            video_id (str): YouTube video ID
        
        Returns:
            List[Dict]: List of text chunks for the video
        """
        session = self.get_session()
        try:
            # Get the video record first
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if not video:
                return []
            
            # Get all chunks for this video
            chunks = session.query(TextChunk).filter(TextChunk.video_id == video.id).order_by(TextChunk.start_time).all()
            result = []
            for chunk in chunks:
                result.append({
                    'id': chunk.id,
                    'video_id': video_id,
                    'start_time': chunk.start_time,
                    'end_time': chunk.end_time,
                    'text': chunk.text,
                    'word_count': chunk.word_count,
                    'created_at': chunk.created_at
                })
            return result
            
        except Exception as e:
            print(f"Error getting text chunks for video {video_id}: {str(e)}")
            return []
        finally:
            session.close()
    
    def get_frames_by_video(self, video_id: str) -> List[Dict]:
        """
        Get all frames for a specific video
        
        Args:
            video_id (str): YouTube video ID
        
        Returns:
            List[Dict]: List of frames for the video
        """
        session = self.get_session()
        try:
            # Get the video record first
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if not video:
                return []
            
            # Get all frames for this video
            frames = session.query(Frame).filter(Frame.video_id == video.id).order_by(Frame.timestamp).all()
            result = []
            for frame in frames:
                result.append({
                    'id': frame.id,
                    'video_id': video_id,
                    'frame_path': frame.frame_path,
                    'timestamp': frame.timestamp,
                    'frame_number': frame.frame_number,
                    'text_chunk_id': frame.text_chunk_id,
                    'created_at': frame.created_at
                })
            return result
            
        except Exception as e:
            print(f"Error getting frames for video {video_id}: {str(e)}")
            return []
        finally:
            session.close()
    
    def list_videos(self, limit: int = None, offset: int = 0) -> List[Dict]:
        """
        List videos with optional pagination
        
        Args:
            limit (int, optional): Maximum number of videos to return
            offset (int): Number of videos to skip
        
        Returns:
            List[Dict]: List of videos
        """
        session = self.get_session()
        try:
            query = session.query(Video).order_by(Video.created_at.desc())
            
            if offset > 0:
                query = query.offset(offset)
            if limit:
                query = query.limit(limit)
            
            videos = query.all()
            result = []
            for video in videos:
                result.append({
                    'id': video.id,
                    'video_id': video.video_id,
                    'title': video.title,
                    'duration': video.duration,
                    'channel': video.channel,
                    'upload_date': video.upload_date,
                    'file_path': video.file_path,
                    'created_at': video.created_at
                })
            return result
            
        except Exception as e:
            print(f"Error listing videos: {str(e)}")
            return []
        finally:
            session.close()
    
    def list_videos(self, limit: Optional[int] = None, 
                   sort_by: str = "created_at", 
                   order: str = "desc") -> List[Dict]:
        """
        List all videos with optional sorting and limiting
        
        Args:
            limit: Maximum number of videos to return
            sort_by: Field to sort by (created_at, title, duration)
            order: Sort order (asc, desc)
            
        Returns:
            List[Dict]: List of video dictionaries
        """
        session = self.get_session()
        try:
            query = session.query(Video)
            
            # Apply sorting
            if sort_by == "title":
                sort_field = Video.title
            elif sort_by == "duration":
                sort_field = Video.duration
            else:  # default to created_at
                sort_field = Video.created_at
            
            if order.lower() == "asc":
                query = query.order_by(sort_field.asc())
            else:
                query = query.order_by(sort_field.desc())
            
            # Apply limit
            if limit:
                query = query.limit(limit)
            
            videos = query.all()
            
            return [{
                'id': video.video_id,
                'title': video.title,
                'duration': video.duration,
                'channel': video.channel,
                'upload_date': video.upload_date,
                'file_path': video.file_path,
                'created_at': video.created_at.isoformat() if video.created_at else None,
                'url': getattr(video, 'url', None)
            } for video in videos]
            
        except Exception as e:
            print(f"Error listing videos: {str(e)}")
            return []
        finally:
            session.close()
    
    def delete_video(self, video_id: str) -> bool:
        """
        Delete a video and all associated data
        
        Args:
            video_id (str): YouTube video ID
        
        Returns:
            bool: True if successful, False otherwise
        """
        session = self.get_session()
        try:
            video = session.query(Video).filter(Video.video_id == video_id).first()
            if video:
                session.delete(video)  # Cascade will delete related chunks and frames
                session.commit()
                print(f"Video {video_id} and all associated data deleted")
                return True
            else:
                print(f"Video {video_id} not found")
                return False
                
        except Exception as e:
            session.rollback()
            print(f"Error deleting video: {str(e)}")
            return False
        finally:
            session.close()

# Example usage and testing
# Main function commented out - this module should be imported only 
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # # Initialize database
    # db = Database("test_youtube_rag.db")
    # 
    # # Create tables
    # print("Creating database tables...")
    # db.create_tables()
    # 
    # # Example data insertion
    # video_data = {
    #     'video_id': 'test123',
    #     'title': 'Test Video',
    #     'duration': 120.5,
    #     'channel': 'Test Channel',
    #     'upload_date': '20250820',
    #     'file_path': '/path/to/video.mp4'
    # }
    # 
    # print("\nInserting test video...")
    # video_db_id = db.insert_video(video_data)
    # 
    # if video_db_id:
    #     # Example transcription data
    #     transcription_data = {
    #         'segments': [
    #             {'text': 'Hello and welcome to this video', 'start': 0.0, 'end': 3.5},
    #             {'text': 'Today we will be discussing...', 'start': 3.5, 'end': 7.0},
    #             {'text': 'This is very important information', 'start': 7.0, 'end': 10.5}
    #         ]
    #     }
    #     
    #     print("Inserting test text chunks...")
    #     db.insert_chunks('test123', transcription_data)
    #     
    #     # Example frame paths
    #     frame_paths = [
    #         '/path/to/frame_0001_t1.5s.jpg',
    #         '/path/to/frame_0002_t4.0s.jpg',
    #         '/path/to/frame_0003_t8.5s.jpg'
    #     ]
    #     
    #     print("Inserting test frames...")
    #     db.insert_frames('test123', frame_paths)
    #     
    #     # Test time range queries
    #     print("\nTesting time range queries...")
    #     chunks = db.get_chunks_by_time_range('test123', 2.0, 8.0)
    #     print(f"Found {len(chunks)} chunks in time range 2.0-8.0 seconds")
    #     
    #     frames = db.get_frames_by_time_range('test123', 2.0, 8.0)
    #     print(f"Found {len(frames)} frames in time range 2.0-8.0 seconds")
    #     
    #     # Get video info
    #     video_info = db.get_video_by_id('test123')
    #     print(f"\nVideo info: {video_info['title'] if video_info else 'Not found'}")
    # 
    # print("\nDatabase testing completed!")
