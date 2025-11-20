import os
import logging
import base64
import requests
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from PIL import Image
import json
from config import Config

# Load OpenAI API key
from dotenv import load_dotenv
load_dotenv()

class ImageAnalyzer:
    """
    Advanced image analysis using OpenAI GPT-4 Vision for frame content understanding
    """
    
    def __init__(self, log_level: str = None, model_name: str = None):
        """Initialize the image analyzer"""
        # Load configuration
        self.config = Config()
        
        # Set parameters with config fallbacks
        log_level = log_level or self.config.get('logging.level', 'INFO')
        self.model = model_name or self.config.get('models.llm.name', 'gpt-4o')
        
        self.logger = logging.getLogger(f"{__name__}.ImageAnalyzer")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        # Initialize OpenAI client
        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.base_url = "https://api.openai.com/v1/chat/completions"
        
        self.logger.info(f"ImageAnalyzer initialized with {self.model}")
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 for API"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            self.logger.error(f"Failed to encode image {image_path}: {str(e)}")
            return ""
    
    def analyze_single_frame(self, image_path: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze a single video frame to extract content description
        
        Args:
            image_path (str): Path to the image file
            context (str): Optional context about the video/timestamp
            
        Returns:
            Dict containing analysis results
        """
        try:
            self.logger.info(f"Analyzing frame: {Path(image_path).name}")

            # Check if file exists
            if not os.path.exists(image_path):
                return {"error": f"Image file not found: {image_path}"}
            
            # Encode image
            base64_image = self.encode_image_to_base64(image_path)
            if not base64_image:
                return {"error": "Failed to encode image"}
            
            # Prepare the prompt
            system_prompt = """You are an expert at analyzing video frames. Provide a detailed but concise description of what you see in this image. Focus on:

1. **Objects and Elements**: What specific objects, UI elements, text, charts, diagrams, or visual elements are visible?
2. **Content Type**: Is this a presentation slide, diagram, chart, code, person speaking, etc.?
3. **Text Content**: If there's readable text, transcribe the key points
4. **Visual Elements**: Describe charts, graphs, diagrams, or visual representations
5. **Context**: What might this frame be explaining or demonstrating?

Provide your response in this JSON format:
{
    "description": "Detailed description of the frame",
    "content_type": "presentation_slide|diagram|chart|code|person|text|other",
    "key_objects": ["list", "of", "main", "objects"],
    "visible_text": "Any readable text in the image",
    "visual_elements": ["charts", "graphs", "diagrams", "etc"],
    "likely_topic": "What this frame is likely discussing",
    "searchable_keywords": ["keyword1", "keyword2", "keyword3"]
}"""
            
            user_prompt = "Analyze this video frame and provide detailed information about its content."
            if context:
                user_prompt += f"\n\nAdditional context: {context}"
            
            # Make API request
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 1000,
                "temperature": 0.1
            }
            
            response = requests.post(self.base_url, headers=headers, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                # Try to parse JSON response
                try:
                    # Clean the response - remove markdown code blocks if present
                    clean_content = content.strip()
                    if clean_content.startswith('```json'):
                        clean_content = clean_content[7:]  # Remove ```json
                    if clean_content.startswith('```'):
                        clean_content = clean_content[3:]  # Remove ```
                    if clean_content.endswith('```'):
                        clean_content = clean_content[:-3]  # Remove trailing ```
                    clean_content = clean_content.strip()
                    
                    analysis = json.loads(clean_content)
                    analysis['success'] = True
                    analysis['image_path'] = image_path
                    
                    self.logger.info(f"Frame analyzed: {analysis.get('content_type', 'unknown')} - {analysis.get('likely_topic', 'N/A')}")
                    return analysis
                    
                except json.JSONDecodeError:
                    # Fallback if JSON parsing fails
                    self.logger.warning("Failed to parse JSON response, using fallback")
                    return {
                        "success": True,
                        "image_path": image_path,
                        "description": content,
                        "content_type": "unknown",
                        "key_objects": [],
                        "visible_text": "",
                        "visual_elements": [],
                        "likely_topic": "analysis_available",
                        "searchable_keywords": [],
                        "raw_response": content
                    }
            else:
                error_msg = f"API request failed: {response.status_code} - {response.text}"
                self.logger.error(error_msg)
                return {"error": error_msg}
                
        except Exception as e:
            error_msg = f"Failed to analyze frame {image_path}: {str(e)}"
            self.logger.error(error_msg)
            return {"error": error_msg}
    
    def analyze_frame_batch(self, image_paths: List[str], context: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Analyze multiple frames in batch
        
        Args:
            image_paths (List[str]): List of image file paths
            context (str): Optional context about the video
            
        Returns:
            List of analysis results
        """
        self.logger.info(f"Analyzing batch of {len(image_paths)} frames")
        
        results = []
        for i, image_path in enumerate(image_paths, 1):
            self.logger.info(f"Processing frame {i}/{len(image_paths)}")
            
            # Add frame-specific context
            frame_context = context
            if context:
                frame_context += f" (Frame {i} of {len(image_paths)})"
            
            result = self.analyze_single_frame(image_path, frame_context)
            results.append(result)
            
            # Small delay to avoid rate limiting
            import time
            time.sleep(0.5)
        
        successful_analyses = sum(1 for r in results if r.get('success'))
        self.logger.info(f"Batch analysis complete: {successful_analyses}/{len(image_paths)} successful")
        
        return results
    
    def generate_visual_summary(self, analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate a comprehensive visual summary from multiple frame analyses
        
        Args:
            analyses (List[Dict]): List of frame analysis results
            
        Returns:
            Dict containing visual summary
        """
        try:
            self.logger.info(f"Generating visual summary from {len(analyses)} analyses")
            
            # Filter successful analyses
            successful_analyses = [a for a in analyses if a.get('success')]
            if not successful_analyses:
                return {"error": "No successful analyses to summarize"}
            
            # Aggregate information
            all_content_types = [a.get('content_type', 'unknown') for a in successful_analyses]
            all_topics = [a.get('likely_topic', '') for a in successful_analyses if a.get('likely_topic')]
            all_keywords = []
            all_visual_elements = []
            all_objects = []
            all_descriptions = []
            
            for analysis in successful_analyses:
                all_keywords.extend(analysis.get('searchable_keywords', []))
                all_visual_elements.extend(analysis.get('visual_elements', []))
                all_objects.extend(analysis.get('key_objects', []))
                all_descriptions.append(analysis.get('description', ''))
            
            # Create summary
            from collections import Counter
            
            summary = {
                "success": True,
                "total_frames_analyzed": len(successful_analyses),
                "content_types": dict(Counter(all_content_types)),
                "top_topics": list(Counter(all_topics).most_common(5)),
                "common_keywords": list(Counter(all_keywords).most_common(10)),
                "visual_elements_found": list(set(all_visual_elements)),
                "common_objects": list(Counter(all_objects).most_common(10)),
                "frame_descriptions": all_descriptions,
                "searchable_content": {
                    "keywords": list(set(all_keywords)),
                    "topics": list(set(all_topics)),
                    "objects": list(set(all_objects)),
                    "visual_elements": list(set(all_visual_elements))
                }
            }
            
            self.logger.info(f"Visual summary generated: {summary['content_types']}")
            return summary
            
        except Exception as e:
            error_msg = f"Failed to generate visual summary: {str(e)}"
            self.logger.error(error_msg)
            return {"error": error_msg}
    
    def search_frames_by_content(self, analyses: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        """
        Search through analyzed frames based on content similarity
        
        Args:
            analyses (List[Dict]): Frame analysis results
            query (str): Search query
            
        Returns:
            List of matching frames ranked by relevance
        """
        try:
            self.logger.info(f"Searching frames for: '{query}'")
            
            query_lower = query.lower()
            matches = []
            
            for analysis in analyses:
                if not analysis.get('success'):
                    continue
                
                # Calculate relevance score
                score = 0
                
                # Check description
                description = analysis.get('description', '').lower()
                if query_lower in description:
                    score += 3
                
                # Check keywords
                keywords = [k.lower() for k in analysis.get('searchable_keywords', [])]
                for keyword in keywords:
                    if query_lower in keyword or keyword in query_lower:
                        score += 2
                
                # Check topic
                topic = analysis.get('likely_topic', '').lower()
                if query_lower in topic:
                    score += 2
                
                # Check objects
                objects = [o.lower() for o in analysis.get('key_objects', [])]
                for obj in objects:
                    if query_lower in obj or obj in query_lower:
                        score += 1
                
                # Check visible text
                visible_text = analysis.get('visible_text', '').lower()
                if query_lower in visible_text:
                    score += 2
                
                if score > 0:
                    match = analysis.copy()
                    match['relevance_score'] = score
                    matches.append(match)
            
            # Sort by relevance score
            matches.sort(key=lambda x: x['relevance_score'], reverse=True)
            
            self.logger.info(f"Found {len(matches)} matching frames")
            return matches
            
        except Exception as e:
            self.logger.error(f"Failed to search frames: {str(e)}")
            return []


# Database integration for storing image analyses
class ImageAnalysisDB:
    """
    Database integration for storing and retrieving image analysis results
    """
    
    def __init__(self, db_path: str = "image_analysis.db"):
        """Initialize the image analysis database"""
        self.db_path = db_path
        self.logger = logging.getLogger(f"{__name__}.ImageAnalysisDB")
        
        # Import SQLAlchemy components
        from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, JSON, Float
        from sqlalchemy.ext.declarative import declarative_base
        from sqlalchemy.orm import sessionmaker
        from datetime import datetime
        
        # Define the analysis table
        Base = declarative_base()
        
        class FrameAnalysis(Base):
            __tablename__ = 'frame_analyses'
            
            id = Column(Integer, primary_key=True, autoincrement=True)
            video_id = Column(String(50), nullable=False, index=True)
            frame_path = Column(String(1000), nullable=False)
            timestamp = Column(Float, nullable=False)
            analysis_result = Column(JSON, nullable=False)  # Store the complete analysis
            description = Column(Text, nullable=True)  # For easy text search
            content_type = Column(String(100), nullable=True)
            searchable_text = Column(Text, nullable=True)  # Combined searchable content
            created_at = Column(DateTime, default=datetime.utcnow)
        
        self.FrameAnalysis = FrameAnalysis
        self.Base = Base
        
        # Create database connection
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        self.create_tables()
    
    def create_tables(self):
        """Create database tables"""
        try:
            self.Base.metadata.create_all(bind=self.engine)
            self.logger.info(f"Image analysis database created: {self.db_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create tables: {str(e)}")
            return False
    
    def store_analysis(self, video_id: str, frame_path: str, timestamp: float, analysis: Dict[str, Any]) -> bool:
        """Store frame analysis in database"""
        session = self.SessionLocal()
        try:
            # Prepare searchable text
            searchable_parts = []
            if analysis.get('description'):
                searchable_parts.append(analysis['description'])
            if analysis.get('visible_text'):
                searchable_parts.append(analysis['visible_text'])
            if analysis.get('likely_topic'):
                searchable_parts.append(analysis['likely_topic'])
            if analysis.get('searchable_keywords'):
                searchable_parts.extend(analysis['searchable_keywords'])
            
            searchable_text = ' '.join(searchable_parts)
            
            # Create record
            frame_analysis = self.FrameAnalysis(
                video_id=video_id,
                frame_path=frame_path,
                timestamp=timestamp,
                analysis_result=analysis,
                description=analysis.get('description', ''),
                content_type=analysis.get('content_type', 'unknown'),
                searchable_text=searchable_text
            )
            
            session.add(frame_analysis)
            session.commit()
            
            self.logger.info(f"Stored analysis for frame at {timestamp}s")
            return True
            
        except Exception as e:
            session.rollback()
            self.logger.error(f"Failed to store analysis: {str(e)}")
            return False
        finally:
            session.close()
    
    def get_analyses_by_video(self, video_id: str) -> List[Dict[str, Any]]:
        """Get all frame analyses for a video"""
        session = self.SessionLocal()
        try:
            analyses = session.query(self.FrameAnalysis).filter(
                self.FrameAnalysis.video_id == video_id
            ).order_by(self.FrameAnalysis.timestamp).all()
            
            results = []
            for analysis in analyses:
                result = analysis.analysis_result.copy()
                result['frame_path'] = analysis.frame_path
                result['timestamp'] = analysis.timestamp
                result['db_id'] = analysis.id
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get analyses: {str(e)}")
            return []
        finally:
            session.close()
    
    def search_by_content(self, video_id: str, query: str) -> List[Dict[str, Any]]:
        """Search frame analyses by content"""
        session = self.SessionLocal()
        try:
            # Simple text search in searchable_text field
            analyses = session.query(self.FrameAnalysis).filter(
                self.FrameAnalysis.video_id == video_id,
                self.FrameAnalysis.searchable_text.contains(query.lower())
            ).order_by(self.FrameAnalysis.timestamp).all()
            
            results = []
            for analysis in analyses:
                result = analysis.analysis_result.copy()
                result['frame_path'] = analysis.frame_path
                result['timestamp'] = analysis.timestamp
                result['db_id'] = analysis.id
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to search analyses: {str(e)}")
            return []
        finally:
            session.close()
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the image analysis database
        
        Returns:
            Dict: Health status information
        """
        try:
            session = self.SessionLocal()
            
            # Test database connection
            connection_test = session.execute("SELECT 1").fetchone()
            
            # Count total analyses
            total_analyses = session.query(self.FrameAnalysis).count()
            
            # Count unique videos
            unique_videos = session.query(self.FrameAnalysis.video_id).distinct().count()
            
            session.close()
            
            return {
                'status': 'healthy',
                'database_path': self.db_path,
                'connection': 'active',
                'total_analyses': total_analyses,
                'videos_with_analyses': unique_videos,
                'table_exists': True
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'database_path': self.db_path
            }


# Example usage and testing
# Main function commented out - this module should be imported only
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # print(" ADVANCED IMAGE ANALYSIS TESTING")
    # print("=" * 50)
    # 
    # # Test with a sample image (you would use actual video frames)
    # try:
    #     analyzer = ImageAnalyzer()
    #     
    #     # You can test with any image file
    #     # test_image = "path/to/sample/frame.jpg"
    #     # result = analyzer.analyze_single_frame(test_image, "Test video frame")
    #     # print(f"Analysis result: {result}")
    #     
    #     print("ImageAnalyzer initialized successfully!")
    #     print("To use: provide video frame paths for analysis")
    #     
    #     # Test database
    #     db = ImageAnalysisDB("test_image_analysis.db")
    #     print("ImageAnalysisDB initialized successfully!")
    #     
    # except Exception as e:
    #     print(f"Error during testing: {str(e)}")
    #     print("Make sure OPENAI_API_KEY is set in your .env file")
