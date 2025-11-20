import logging
import time
from typing import Dict, List, Any, Optional
import json
import os
from dataclasses import dataclass

# Import our components
from integrated_processor import VideoRAGProcessor
from result_synthesizer import ResultSynthesizer, QueryResult
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VideoQASystem:
    """
    Main Q&A interface for the multimodal video RAG system.
    Combines retrieval and synthesis for complete question answering across text and visual content.
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize the Q&A system with processor and synthesizer.
        
        Args:
            model_name: LLM model name to use for synthesis (defaults to config value)
        """
        
        # Load configuration
        self.config = Config()
        
        # Use config default if model_name not provided
        model_name = model_name or self.config.get('models.llm.name', 'gpt-4o')
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing Video Q&A System...")
        
        # Initialize components
        try:
            self.processor = VideoRAGProcessor()
            self.synthesizer = ResultSynthesizer(model_name=model_name)
            self.logger.info("Q&A System initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize Q&A system: {e}")
            raise
        
        # System statistics
        self.query_count = 0
        self.query_history = []
    
    def ask(self, query: str, video_id: Optional[str] = None, top_k: int = 8, 
            include_synthesis: bool = True) -> Dict[str, Any]:
        """
        Ask questions about video content with intelligent retrieval and synthesis.
        
        Args:
            query: Natural language question about video content
            video_id: Specific video ID to search (if None, searches all videos)
            top_k: Number of relevant results to retrieve from database
            include_synthesis: Whether to generate synthesized response using LLM
            
        Returns:
            Complete Q&A response containing:
            - retrieval: Classification, raw results, and retrieval strategy used
            - synthesis: LLM-generated response (if include_synthesis=True)
            - performance: Timing metrics for retrieval and synthesis
            - system_info: Query metadata and strategy information
        """
        
        start_time = time.time()
        self.query_count += 1
        
        self.logger.info(f"Processing query #{self.query_count}: '{query}'")
        
        try:
            # Step 1: Retrieve relevant content
            retrieval_results = self.processor.query_video(
                query=query,
                video_id=video_id,
                top_k=top_k
            )
            
            retrieval_time = time.time() - start_time
            
            # Step 2: Synthesize response if requested
            if include_synthesis:
                synthesis_start = time.time()
                
                # Convert to QueryResult format
                query_result = QueryResult(
                    query=query,
                    classification=retrieval_results['classification'],
                    results=retrieval_results['results'],
                    retrieval_strategy=retrieval_results['classification']['type']
                )
                
                # Generate synthesized response
                synthesis_results = self.synthesizer.synthesize_response(query_result)
                synthesis_time = time.time() - synthesis_start
            else:
                synthesis_results = None
                synthesis_time = 0
            
            total_time = time.time() - start_time
            
            # Build complete response
            response = {
                'query': query,
                'video_id': video_id,
                'query_id': self.query_count,
                'timestamp': time.time(),
                
                # Retrieval information
                'retrieval': {
                    'strategy': retrieval_results['classification']['type'],
                    'confidence': retrieval_results['classification']['confidence'],
                    'reasoning': retrieval_results['classification'].get('reasoning', ''),
                    'results_count': len(retrieval_results['results']),
                    'raw_results': retrieval_results['results'],
                    'processing_time': retrieval_time
                },
                
                # Synthesis information
                'synthesis': synthesis_results if include_synthesis else None,
                
                # Performance metrics
                'performance': {
                    'retrieval_time': retrieval_time,
                    'synthesis_time': synthesis_time,
                    'total_time': total_time,
                    'results_retrieved': len(retrieval_results['results'])
                },
                
                # System info
                'system_info': {
                    'query_count': self.query_count,
                    'retrieval_strategy_used': retrieval_results['classification']['type']
                }
            }
            
            # Log performance
            self.logger.info(f"Query completed in {total_time:.2f}s (retrieval: {retrieval_time:.2f}s, synthesis: {synthesis_time:.2f}s)")
            
            # Store in history
            self.query_history.append({
                'query': query,
                'strategy': retrieval_results['classification']['type'],
                'confidence': retrieval_results['classification']['confidence'],
                'results_count': len(retrieval_results['results']),
                'total_time': total_time
            })
            
            return response
            
        except Exception as e:
            self.logger.error(f"Error processing query: {e}")
            return {
                'query': query,
                'error': str(e),
                'timestamp': time.time()
            }
    
    def get_simple_answer(self, query: str, video_id: Optional[str] = None) -> str:
        """
        Get a simple string answer to a question for quick responses.
        
        Args:
            query: Natural language question about video content
            video_id: Specific video ID to search (if None, searches all videos)
            
        Returns:
            Simple string response from LLM synthesis, or error message if failed
        """
        
        response = self.ask(query, video_id, include_synthesis=True)
        
        if 'error' in response:
            return f"Error: {response['error']}"
        
        if response['synthesis']:
            return response['synthesis']['response']
        else:
            return "Unable to generate response"
    
    def _display_response(self, response: Dict[str, Any]):
        """
        Display complete RAG pipeline transparency showing what documents are retrieved,
        what content goes to LLM, and the final LLM response.
        
        Args:
            response: Complete response dictionary from ask() method
        """
        
        retrieval = response['retrieval']
        
        # 1. QUERY CLASSIFICATION
        print(f"\nQUERY ANALYSIS")
        print("=" * 80)
        print(f"Query: \"{response['query']}\"")
        print(f"Strategy: {retrieval['strategy']} (confidence: {retrieval['confidence']:.1%})")
        print(f"Reasoning: {retrieval['reasoning']}")
        
        # 2. DOCUMENTS RETRIEVED FROM DATABASE
        print(f"\nDOCUMENTS RETRIEVED FROM DATABASE ({retrieval['results_count']} items)")
        print("=" * 80)
        
        if retrieval['raw_results']:
            text_docs = []
            image_docs = []
            description_docs = []
            other_docs = []
            
            # Categorize retrieved documents
            for i, result in enumerate(retrieval['raw_results'], 1):
                if isinstance(result, dict):
                    metadata = result.get('metadata', {})
                    result_type = metadata.get('type', 'unknown')
                    
                    # Extract the actual content
                    content = None
                    content_source = None
                    for source in ['document', 'content', 'text', 'chunk_text']:
                        if source in result and result[source]:
                            content = result[source]
                            content_source = source
                            break
                    
                    if not content and metadata.get('chunk_text'):
                        content = metadata['chunk_text']
                        content_source = 'metadata.chunk_text'
                    
                    doc_info = {
                        'number': i,
                        'type': result_type,
                        'content': content,
                        'content_source': content_source,
                        'score': result.get('score', 'N/A'),
                        'metadata': metadata,
                        'timestamp': metadata.get('timestamp', 'N/A'),
                        'video_id': metadata.get('video_id', 'N/A'),
                        'frame_path': metadata.get('frame_path', None)
                    }
                    
                    # Categorize by type
                    if result_type == 'transcription' or 'transcript' in str(result_type):
                        text_docs.append(doc_info)
                    elif result_type == 'image' or 'frame' in str(result_type):
                        image_docs.append(doc_info)
                    elif 'description' in str(result_type) or 'visual' in str(result_type):
                        description_docs.append(doc_info)
                    else:
                        other_docs.append(doc_info)
            
            # Display each category
            if text_docs:
                print(f"\nTEXT DOCUMENTS ({len(text_docs)} items):")
                print("-" * 60)
                for doc in text_docs:
                    print(f"#{doc['number']} | Score: {doc['score']} | Time: {doc['timestamp']} | Video: {doc['video_id']}")
                    if doc['content']:
                        content_preview = str(doc['content'])[:300]
                        print(f"Content: {content_preview}{'...' if len(str(doc['content'])) > 300 else ''}")
                    print()
            
            if description_docs:
                print(f"\nVISUAL DESCRIPTIONS ({len(description_docs)} items):")
                print("-" * 60)
                for doc in description_docs:
                    print(f"#{doc['number']} | Score: {doc['score']} | Time: {doc['timestamp']} | Video: {doc['video_id']}")
                    if doc['frame_path']:
                        print(f"Image: {doc['frame_path']}")
                    if doc['content']:
                        content_preview = str(doc['content'])[:300]
                        print(f"Description: {content_preview}{'...' if len(str(doc['content'])) > 300 else ''}")
                    print()
            
            if image_docs:
                print(f"\nIMAGE FILES ({len(image_docs)} items):")
                print("-" * 60)
                for doc in image_docs:
                    print(f"#{doc['number']} | Score: {doc['score']} | Time: {doc['timestamp']} | Video: {doc['video_id']}")
                    if doc['frame_path']:
                        print(f"File: {doc['frame_path']}")
                    if doc['content']:
                        print(f"Content: {str(doc['content'])[:200]}...")
                    print()
            
            if other_docs:
                print(f"\nOTHER DOCUMENTS ({len(other_docs)} items):")
                print("-" * 60)
                for doc in other_docs:
                    print(f"#{doc['number']} | Type: {doc['type']} | Score: {doc['score']}")
                    if doc['content']:
                        print(f"Content: {str(doc['content'])[:200]}...")
                    print()
        
        else:
            print("NO DOCUMENTS RETRIEVED FROM DATABASE")
        
        # 3. CONTENT PASSED TO LLM
        print(f"\nCONTENT PASSED TO LLM FOR SYNTHESIS")
        print("=" * 80)
        
        if response['synthesis']:
            synthesis = response['synthesis']
            
            # Show the context that was sent to LLM
            print("Context sent to LLM:")
            print("-" * 40)
            
            # Extract context from synthesis response (this might need adjustment based on actual structure)
            if 'context_used' in synthesis:
                print(synthesis['context_used'])
            elif 'prompt_context' in synthesis:
                print(synthesis['prompt_context'])
            else:
                # Reconstruct the context from retrieved documents
                print("Reconstructed context from retrieved documents:")
                context_parts = []
                for result in retrieval['raw_results']:
                    if isinstance(result, dict):
                        content = None
                        for source in ['document', 'content', 'text', 'chunk_text']:
                            if source in result and result[source]:
                                content = result[source]
                                break
                        if not content and result.get('metadata', {}).get('chunk_text'):
                            content = result['metadata']['chunk_text']
                        
                        if content:
                            context_parts.append(str(content))
                
                if context_parts:
                    combined_context = "\n\n".join(context_parts)
                    print(f"{combined_context[:1000]}{'...' if len(combined_context) > 1000 else ''}")
                else:
                    print("No text content found in retrieved documents")
            
            print()
        else:
            print("NO CONTENT WAS PASSED TO LLM (synthesis disabled or failed)")
        
        # 4. COMPLETE LLM RESPONSE
        print(f"\nCOMPLETE LLM RESPONSE")
        print("=" * 80)
        
        if response['synthesis']:
            print("Generated Response:")
            print("-" * 60)
            print(response['synthesis']['response'])
            print("-" * 60)
            
            # Show sources breakdown
            if 'sources' in response['synthesis']:
                sources = response['synthesis']['sources']
                print(f"\nSOURCES USED IN RESPONSE:")
                print(f"Total sources: {sources.get('total_sources', 'N/A')}")
                for key, value in sources.items():
                    if key != 'total_sources' and value:
                        print(f"• {key.replace('_', ' ').title()}: {value}")
        else:
            print("NO LLM RESPONSE GENERATED")
        
        # 5. PERFORMANCE METRICS
        perf = response['performance']
        print(f"\nPERFORMANCE METRICS:")
        print("=" * 80)
        print(f"Total Time: {perf['total_time']:.2f}s")
        print(f"Retrieval Time: {perf['retrieval_time']:.2f}s")
        print(f"Synthesis Time: {perf['synthesis_time']:.2f}s")
        print(f"Results Retrieved: {perf['results_retrieved']}")
        print("=" * 80)
    
    def interactive_session(self, video_id: Optional[str] = None):
        """
        Start an interactive Q&A session with command line interface.
        
        Args:
            video_id: Optional specific video to focus queries on
        """
        
        print("Welcome to the Multimodal Video Q&A System!")
        print("=" * 60)
        print()
        
        if video_id:
            print(f"Focused on video: {video_id}")
        else:
            print("Searching across all available videos")
        
        print()
        print("Available query types:")
        print("  • Visual: 'What diagrams are shown?', 'Show me charts'")
        print("  • Conceptual: 'What is the main concept?', 'Explain the theory'")
        print("  • Temporal: 'What happens at 2:30?', 'Show me the beginning'")
        print("  • Comprehensive: 'Give me an overview', 'Summarize the video'")
        print()
        print("Commands: 'quit' to exit, 'stats' for statistics, 'help' for help")
        print("=" * 60)
        
        while True:
            try:
                query = input("\nYour question: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\nThank you for using the Video Q&A System!")
                    break
                
                elif query.lower() == 'stats':
                    self._show_statistics()
                    continue
                
                elif query.lower() == 'videos':
                    self._show_videos()
                    continue
                
                elif query.lower() == 'help':
                    self._show_help()
                    continue
                
                # Process the query
                print(f"\nProcessing: '{query}'...")
                
                response = self.ask(query, video_id=video_id)
                
                if 'error' in response:
                    print(f"Error: {response['error']}")
                else:
                    # Display the complete RAG pipeline transparency
                    self._display_response(response)
                
            except KeyboardInterrupt:
                print("\n\nSession interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"Unexpected error: {e}")
                continue
    
    def _show_statistics(self):
        """Display session statistics including query counts and performance metrics"""
        print(f"\nSESSION STATISTICS")
        print("=" * 50)
        print(f"Total queries: {self.query_count}")
        
        if self.query_history:
            avg_time = sum(h['total_time'] for h in self.query_history) / len(self.query_history)
            print(f"Average response time: {avg_time:.2f}s")
            
            # Strategy breakdown
            strategies = {}
            for h in self.query_history:
                strategy = h['strategy']
                if strategy not in strategies:
                    strategies[strategy] = 0
                strategies[strategy] += 1
            
            print("\nStrategy usage:")
            for strategy, count in strategies.items():
                print(f"  • {strategy}: {count} queries")
        
        print("=" * 50)
    
    def _show_help(self):
        """Display help information and usage examples"""
        print(f"\nHELP & GUIDANCE")
        print("=" * 50)
        print("Query Types & Examples:")
        print("  Visual: 'What diagrams are shown?', 'Show me the chart at 5:30'")
        print("  Conceptual: 'What is machine learning?', 'Explain the main concept'")
        print("  Temporal: 'What happens at 2:30?', 'Show me the introduction'")
        print("  Comprehensive: 'Summarize the video', 'Give me an overview'")
        print()
        print("Commands:")
        print("  • 'stats' - Show session statistics")
        print("  • 'videos' - List all processed videos")
        print("  • 'help' - Show this help")
        print("  • 'quit' or 'exit' - End session")
        print()
        print("Tips:")
        print("  • Be specific about what you're looking for")
        print("  • Include timestamps for temporal queries")
        print("  • Ask follow-up questions for clarification")
        print("=" * 50)
    
    def _show_videos(self):
        """Display list of all processed videos in the database"""
        try:
            print(f"\nPROCESSED VIDEOS")
            print("=" * 50)
            
            # Get videos from database
            from database_models import Video
            
            # Use the enhanced database properly
            with self.processor.db_manager.get_session() as session:
                videos = session.query(Video).all()
                
                if videos:
                    print(f"Found {len(videos)} processed videos:")
                    print()
                    
                    for i, video in enumerate(videos, 1):
                        title = getattr(video, 'title', 'Unknown Title')[:50]
                        video_id = video.video_id
                        duration = getattr(video, 'duration', 0)
                        
                        # Format duration
                        if duration > 0:
                            mins = int(duration // 60)
                            secs = int(duration % 60)
                            duration_str = f"{mins:02d}:{secs:02d}"
                        else:
                            duration_str = "Unknown"
                        
                        print(f"  {i}. {title}")
                        print(f"     ID: {video_id}")
                        print(f"     Duration: {duration_str}")
                        print()
                    
                    print("To query a specific video, use:")
                    print("   qa.interactive_session(video_id='VIDEO_ID')")
                    print("   or qa.ask('question', video_id='VIDEO_ID')")
                else:
                    print("No videos found in database.")
                    print("Process a video first using integrated_processor.")
                    
        except Exception as e:
            print(f"Error retrieving videos: {e}")
        
        print("=" * 50)
    
    def query_specific_video(self, video_id: str):
        """
        Start an interactive session focused on a specific video.
        
        Args:
            video_id: Video ID to focus queries on
        """
        print(f"Starting session focused on video: {video_id}")
        self.interactive_session(video_id=video_id)


def main():
    """
    Main function to run the interactive Q&A system.
    Initializes the VideoQASystem and starts an interactive session.
    """
    try:
        # Initialize the system
        qa_system = VideoQASystem()
        
        # Start interactive session
        qa_system.interactive_session()
        
    except Exception as e:
        print(f"Failed to start Q&A system: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
