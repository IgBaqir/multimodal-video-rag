import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class QueryResult:
    """Structure for query results from different retrieval strategies"""
    query: str
    classification: Dict
    results: List[Any]
    retrieval_strategy: str
    metadata: Optional[Dict] = None

class ResultSynthesizer:
    """
    Synthesizes results from different retrieval strategies into coherent responses
    Uses strategy-specific prompts for optimal output generation
    """
    
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.logger = logging.getLogger(__name__)
        
        # Initialize OpenAI client (you'll need to install openai package)
        try:
            import openai
            self.client = openai.OpenAI()
            self.logger.info(f"✓ OpenAI client initialized with model: {model_name}")
        except ImportError:
            self.logger.warning("OpenAI package not installed. Install with: pip install openai")
            self.client = None
        except Exception as e:
            self.logger.error(f"Failed to initialize OpenAI client: {e}")
            self.client = None
    
    def synthesize_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """
        Main method to synthesize response based on retrieval strategy
        
        Args:
            query_result: QueryResult object with query, classification, and results
            
        Returns:
            Dict with synthesized response and metadata
        """
        self.logger.info(f"🔄 Synthesizing response for {query_result.classification['type']} query")
        
        # Route to appropriate synthesis strategy
        strategy = query_result.classification['type']
        
        if strategy == 'visual':
            return self._synthesize_visual_response(query_result)
        elif strategy == 'conceptual':
            return self._synthesize_conceptual_response(query_result)
        elif strategy == 'temporal':
            return self._synthesize_temporal_response(query_result)
        elif strategy == 'comprehensive':
            return self._synthesize_comprehensive_response(query_result)
        else:
            return self._synthesize_default_response(query_result)
    
    def _synthesize_visual_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """Synthesize response for visual queries using dual-path results"""
        
        # Extract visual results (frame paths and descriptions)
        frame_paths = []
        visual_descriptions = []
        related_speech = []  # Add speech content for context
        
        for result in query_result.results:
            if isinstance(result, str) and result.endswith('.jpg'):
                frame_paths.append(result)
            elif isinstance(result, dict):
                # Check metadata for type
                metadata = result.get('metadata', {})
                result_type = metadata.get('type', '')
                
                # Extract content from multiple possible fields
                content = None
                for field in ['document', 'content', 'text', 'chunk_text']:
                    if field in result and result[field]:
                        content = result[field]
                        break
                
                if not content and metadata.get('chunk_text'):
                    content = metadata['chunk_text']
                
                if content:
                    # Look for visual descriptions
                    if 'description' in result_type or 'visual' in result_type:
                        visual_descriptions.append(str(content))
                        # Also extract frame path if available
                        frame_path = metadata.get('frame_path')
                        if frame_path and frame_path not in frame_paths:
                            frame_paths.append(frame_path)
                    # Also include speech content that might provide context for visual elements
                    elif 'speech' in result_type or 'transcript' in result_type:
                        related_speech.append(str(content))
        
        # Create visual-specific prompt
        prompt = self._build_visual_prompt(
            query=query_result.query,
            frame_paths=frame_paths,
            descriptions=visual_descriptions,
            related_speech=related_speech  # Pass speech context
        )
        
        # Generate response
        response = self._generate_response(prompt, strategy="visual")
        
        return {
            'response': response,
            'strategy': 'visual',
            'prompt_context': prompt,  # Store the actual prompt sent to LLM
            'sources': {
                'frame_paths': frame_paths,
                'frame_count': len(frame_paths),
                'visual_descriptions': len(visual_descriptions),
                'related_speech': len(related_speech),  # Track speech context
                'total_sources': len(query_result.results),
                'frames_with_timestamps': len([p for p in frame_paths if '_t' in p])
            },
            'confidence': query_result.classification.get('confidence', 0.0)
        }
    
    def _synthesize_conceptual_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """Synthesize response for conceptual queries using text chunks"""
        
        # Extract text content
        text_chunks = []
        timestamps = []
        
        for result in query_result.results:
            if isinstance(result, dict):
                # Extract content from multiple possible fields
                content = None
                for field in ['document', 'content', 'text', 'chunk_text']:
                    if field in result and result[field]:
                        content = result[field]
                        break
                
                # Check metadata for content
                metadata = result.get('metadata', {})
                if not content and metadata.get('chunk_text'):
                    content = metadata['chunk_text']
                
                if content:
                    text_chunks.append(str(content))
                    # Extract timestamp from metadata
                    timestamp = metadata.get('timestamp') or result.get('timestamp') or result.get('start_time')
                    if timestamp:
                        timestamps.append(timestamp)
        
        # Create conceptual-specific prompt
        prompt = self._build_conceptual_prompt(
            query=query_result.query,
            text_chunks=text_chunks,
            timestamps=timestamps
        )
        
        response = self._generate_response(prompt, strategy="conceptual")
        
        return {
            'response': response,
            'strategy': 'conceptual',
            'prompt_context': prompt,  # Store the actual prompt sent to LLM
            'sources': {
                'text_chunks': len(text_chunks),
                'timestamps': timestamps,
                'total_sources': len(query_result.results)
            },
            'confidence': query_result.classification.get('confidence', 0.0)
        }
    
    def _synthesize_temporal_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """Synthesize response for temporal queries using time-aligned content"""
        
        # Extract temporal content
        frames_at_time = []
        speech_at_time = []
        target_timestamp = None
        
        for result in query_result.results:
            if isinstance(result, dict):
                metadata = result.get('metadata', {})
                result_type = metadata.get('type', '')
                
                # Extract timestamp
                timestamp = metadata.get('timestamp') or result.get('timestamp')
                if timestamp is not None:
                    target_timestamp = timestamp
                
                # Extract content from multiple possible fields
                content = None
                for field in ['document', 'content', 'text', 'chunk_text']:
                    if field in result and result[field]:
                        content = result[field]
                        break
                
                if not content and metadata.get('chunk_text'):
                    content = metadata['chunk_text']
                
                if content:
                    # Categorize by type
                    if 'frame' in result_type or 'visual' in result_type or 'description' in result_type:
                        frames_at_time.append({
                            'content': content,
                            'timestamp': timestamp,
                            'frame_path': metadata.get('frame_path'),
                            'type': result_type
                        })
                    elif 'speech' in result_type or 'transcript' in result_type:
                        speech_at_time.append(str(content))
        
        # Create temporal-specific prompt
        prompt = self._build_temporal_prompt(
            query=query_result.query,
            timestamp=target_timestamp,
            frames=frames_at_time,
            speech=speech_at_time
        )
        
        response = self._generate_response(prompt, strategy="temporal")
        
        return {
            'response': response,
            'strategy': 'temporal',
            'prompt_context': prompt,  # Store the actual prompt sent to LLM
            'sources': {
                'timestamp': target_timestamp,
                'frames_count': len(frames_at_time),
                'speech_segments': len(speech_at_time),
                'total_sources': len(query_result.results)
            },
            'confidence': query_result.classification.get('confidence', 0.0)
        }
    
    def _synthesize_comprehensive_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """Synthesize response for comprehensive queries using multi-modal content"""
        
        # Organize all content types
        content_summary = {
            'speech_chunks': [],
            'visual_descriptions': [],
            'frame_paths': [],
            'temporal_samples': []
        }
        
        for result in query_result.results:
            if isinstance(result, str) and result.endswith('.jpg'):
                content_summary['frame_paths'].append(result)
            elif isinstance(result, dict):
                metadata = result.get('metadata', {})
                result_type = metadata.get('type', '')
                
                # Extract content from multiple possible fields
                content = None
                for field in ['document', 'content', 'text', 'chunk_text']:
                    if field in result and result[field]:
                        content = result[field]
                        break
                
                if not content and metadata.get('chunk_text'):
                    content = metadata['chunk_text']
                
                if content:
                    # Categorize by type
                    if 'transcript' in result_type or 'speech' in result_type:
                        content_summary['speech_chunks'].append(str(content))
                    elif 'description' in result_type or 'visual' in result_type:
                        content_summary['visual_descriptions'].append(str(content))
                        # Also add frame path if available
                        frame_path = metadata.get('frame_path')
                        if frame_path:
                            content_summary['frame_paths'].append(frame_path)
                    elif 'frame' in result_type:
                        content_summary['temporal_samples'].append({
                            'content': content,
                            'timestamp': metadata.get('timestamp'),
                            'frame_path': metadata.get('frame_path')
                        })
        
        # Create comprehensive prompt
        prompt = self._build_comprehensive_prompt(
            query=query_result.query,
            content_summary=content_summary
        )
        
        response = self._generate_response(prompt, strategy="comprehensive")
        
        return {
            'response': response,
            'strategy': 'comprehensive',
            'prompt_context': prompt,  # Store the actual prompt sent to LLM
            'sources': {
                'speech_chunks': len(content_summary['speech_chunks']),
                'visual_descriptions': len(content_summary['visual_descriptions']),
                'frame_paths': len(content_summary['frame_paths']),
                'temporal_samples': len(content_summary['temporal_samples']),
                'total_sources': len(query_result.results)
            },
            'confidence': query_result.classification.get('confidence', 0.0)
        }
    
    def _synthesize_default_response(self, query_result: QueryResult) -> Dict[str, Any]:
        """Default synthesis for unclassified queries"""
        
        # Extract available content
        all_content = []
        for result in query_result.results:
            if isinstance(result, str):
                all_content.append(result)
            elif isinstance(result, dict) and 'content' in result:
                all_content.append(result['content'])
        
        prompt = f"""
        Based on the following content from a video, please answer this query: "{query_result.query}"
        
        Available Content:
        {chr(10).join(all_content[:5])}  # Limit to first 5 items
        
        Please provide a helpful and accurate response based on the available information.
        """
        
        response = self._generate_response(prompt, strategy="default")
        
        return {
            'response': response,
            'strategy': 'default',
            'sources': {
                'content_items': len(all_content),
                'total_sources': len(query_result.results)
            },
            'confidence': query_result.classification.get('confidence', 0.0)
        }
    
    def _build_visual_prompt(self, query: str, frame_paths: List[str], descriptions: List[str], related_speech: List[str] = None) -> str:
        """Build specialized prompt for visual queries"""
        
        # Extract timestamps from frame paths for context and pair with descriptions
        frame_info = []
        for i, path in enumerate(frame_paths[:5]):  # Limit to top 5 frames
            if '_t' in path:
                timestamp = path.split('_t')[1].split('s.jpg')[0]
                # Try to pair with corresponding description if available
                desc_info = f" - {descriptions[i][:150]}..." if i < len(descriptions) and len(descriptions[i]) > 150 else (f" - {descriptions[i]}" if i < len(descriptions) else "")
                frame_info.append(f"Frame at {timestamp}s: {path}{desc_info}")
            else:
                # Fallback if timestamp extraction fails
                desc_info = f" - {descriptions[i][:150]}..." if i < len(descriptions) and len(descriptions[i]) > 150 else (f" - {descriptions[i]}" if i < len(descriptions) else "")
                frame_info.append(f"Frame: {path}{desc_info}")
        
        # Build the prompt with comprehensive visual and speech context
        prompt = f"""
        You are analyzing visual content from a video to answer the query: "{query}"
        
        VISUAL EVIDENCE FOUND:
        
        1. RELEVANT FRAMES WITH DESCRIPTIONS:
        {chr(10).join(frame_info)}
        
        2. ADDITIONAL VISUAL DESCRIPTIONS:
        {chr(10).join([f"- {desc}" for desc in descriptions[len(frame_paths):] if len(descriptions) > len(frame_paths)])}"""
        
        # Add speech context if available
        if related_speech:
            prompt += f"""
        
        3. RELATED SPEECH CONTENT (for context):
        {chr(10).join([f"- {speech[:200]}..." if len(speech) > 200 else f"- {speech}" for speech in related_speech[:3]])}"""
        
        prompt += """
        
        INSTRUCTIONS:
        - Focus primarily on visual elements, diagrams, charts, or displayed content
        - Use the frame timestamps to provide precise temporal context (e.g., "At 2:30, the frame shows...")
        - Combine visual descriptions with speech explanations for comprehensive understanding
        - Reference specific frame paths and timestamps when mentioning visual content
        - If frames show diagrams/charts, describe what they illustrate and relate to what the speaker says
        - Be specific about visual details that answer the query, using both frame info and descriptions
        - Analyze the progression of visual content across different timestamps if multiple frames are provided
        - Use speech content to provide context and explanation for what's happening in the visual frames
        
        Please provide a comprehensive answer focusing on the visual aspects while incorporating relevant speech context and precise frame references.
        """
        
        return prompt
    
    def _build_conceptual_prompt(self, query: str, text_chunks: List[str], timestamps: List[float]) -> str:
        """Build specialized prompt for conceptual queries"""
        
        # Combine text with timestamp context
        contextualized_content = []
        for i, chunk in enumerate(text_chunks[:5]):  # Limit to top 5 chunks
            timestamp_info = f" (at {timestamps[i]:.1f}s)" if i < len(timestamps) else ""
            contextualized_content.append(f"Content{timestamp_info}: {chunk}")
        
        prompt = f"""
        You are explaining concepts from a video to answer the query: "{query}"
        
        RELEVANT SPEECH CONTENT:
        {chr(10).join(contextualized_content)}
        
        INSTRUCTIONS:
        - Focus on explaining concepts, theories, or main ideas
        - Synthesize information from multiple segments if needed
        - Use clear, educational language
        - Reference approximate timestamps when discussing specific points
        - Provide comprehensive explanations based on the speech content
        - If multiple concepts are mentioned, organize them logically
        
        Please provide a thorough conceptual explanation based on the video content.
        """
        
        return prompt
    
    def _build_temporal_prompt(self, query: str, timestamp: float, frames: List[Dict], speech: List[str]) -> str:
        """Build specialized prompt for temporal queries"""
        
        timestamp_str = f"{timestamp:.1f}s" if timestamp else "the specified time"
        
        prompt = f"""
        You are describing what happens at a specific time in a video to answer: "{query}"
        
        CONTENT AT {timestamp_str.upper()}:
        
        VISUAL CONTENT:
        {f"{len(frames)} frame(s) available at this timestamp" if frames else "No visual content available"}
        
        SPEECH CONTENT:
        {chr(10).join([f"- {speech_item}" for speech_item in speech]) if speech else "No speech content at this time"}
        
        INSTRUCTIONS:
        - Focus specifically on what happens at {timestamp_str}
        - Describe both visual and audio content if available
        - Be precise about the timing and sequence of events
        - If no content is available at the exact time, mention the closest available content
        - Provide a clear, time-specific description
        
        Please describe exactly what occurs at {timestamp_str} in the video.
        """
        
        return prompt
    
    def _build_comprehensive_prompt(self, query: str, content_summary: Dict) -> str:
        """Build specialized prompt for comprehensive queries"""
        
        speech_preview = content_summary['speech_chunks'][:3]
        visual_preview = content_summary['visual_descriptions'][:3]
        
        prompt = f"""
        You are providing a comprehensive overview of video content to answer: "{query}"
        
        COMPLETE CONTENT ANALYSIS:
        
        SPEECH CONTENT ({len(content_summary['speech_chunks'])} segments):
        {chr(10).join([f"- {chunk[:100]}..." for chunk in speech_preview])}
        
        VISUAL CONTENT ({len(content_summary['visual_descriptions'])} descriptions):
        {chr(10).join([f"- {desc[:100]}..." for desc in visual_preview])}
        
        FRAME COVERAGE: {len(content_summary['frame_paths'])} frames analyzed
        TEMPORAL SAMPLES: {len(content_summary['temporal_samples'])} time points
        
        INSTRUCTIONS:
        - Provide a complete, well-structured overview
        - Synthesize information from both speech and visual content
        - Organize the response logically (introduction, main points, conclusion)
        - Include key concepts, visual elements, and overall themes
        - Make connections between different parts of the content
        - Provide a comprehensive summary that addresses all aspects of the query
        
        Please provide a thorough, comprehensive response covering all aspects of the video content.
        """
        
        return prompt
    
    def _generate_response(self, prompt: str, strategy: str) -> str:
        """Generate response using the language model"""
        
        if not self.client:
            self.logger.warning("OpenAI client not available, returning mock response")
            return f"[Mock Response for {strategy} strategy] Based on the video content analysis..."
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert video content analyst providing precise, helpful responses based on multimodal video analysis."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            self.logger.error(f"Failed to generate response: {e}")
            return f"Error generating response: {str(e)}"
    
    def get_strategy_info(self) -> Dict[str, Dict]:
        """Return information about different synthesis strategies"""
        
        return {
            "visual": {
                "description": "Analyzes visual content, frames, and descriptions",
                "optimal_for": ["diagrams", "charts", "visual elements", "displayed content"],
                "prompt_focus": "Visual analysis and frame-specific descriptions"
            },
            "conceptual": {
                "description": "Synthesizes speech content for concept explanation",
                "optimal_for": ["explanations", "theories", "main ideas", "educational content"],
                "prompt_focus": "Concept synthesis and educational explanations"
            },
            "temporal": {
                "description": "Provides time-specific content analysis",
                "optimal_for": ["specific moments", "sequence of events", "time-based queries"],
                "prompt_focus": "Precise temporal descriptions and event sequences"
            },
            "comprehensive": {
                "description": "Combines all available multimodal content",
                "optimal_for": ["overviews", "summaries", "complete analysis"],
                "prompt_focus": "Holistic synthesis of all content types"
            }
        }

# Example usage and testing
# Main function commented out - this module should be imported only
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
    
    # # Test the synthesizer
    # synthesizer = ResultSynthesizer()
    # 
    # # Mock query result for testing
    # test_result = QueryResult(
    #     query="What technical diagrams are shown?",
    #     classification={"type": "visual", "confidence": 0.8},
    #     results=[
    #         {"type": "visual", "content": "Frame shows a technical diagram with flowchart elements"}
    #     ],
    #     retrieval_strategy="dual_path_visual"
    # )
    # 
    # # Test synthesis
    # response = synthesizer.synthesize_response(test_result)
    # print("Test Response:")
    # print(json.dumps(response, indent=2))
    # 
    # # Show strategy info
    # print("\nAvailable Strategies:")
    # strategies = synthesizer.get_strategy_info()
    # for name, info in strategies.items():
    #     print(f"{name}: {info['description']}")
