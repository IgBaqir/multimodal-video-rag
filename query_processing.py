import re
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import time

@dataclass
class QueryClassification:
    """
    Data class to hold query classification results
    """
    query_type: str
    confidence: float
    metadata: Dict[str, Any]
    reasoning: str

class QueryClassifier:
    """
    Query classifier that categorizes user queries into different types:
    - temporal: Time-based queries (specific timestamps, ranges)
    - conceptual: Content-based queries (topics, concepts, explanations)
    - visual: Image/visual-based queries (charts, diagrams, scenes)
    - comprehensive: General overview or summary queries
    
    Uses keyword matching and regex patterns for classification.
    """
    
    def __init__(self, log_level: str = "INFO"):
        """
        Initialize the QueryClassifier
        
        Args:
            log_level (str): Logging level
        """
        # Setup logging
        logging.basicConfig(level=getattr(logging, log_level.upper()))
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("Initializing QueryClassifier")
        
        # Define keyword patterns for each query type
        self._setup_patterns()
        
        # Define temporal regex patterns
        self._setup_temporal_patterns()
        
        self.logger.info("✓ QueryClassifier initialized successfully")
    
    def _setup_patterns(self):
        """
        Setup keyword patterns for query classification
        """
        # Temporal query keywords
        self.temporal_keywords = {
            'time_references': [
                'at', 'during', 'when', 'timestamp', 'time', 'moment', 'second', 'minute', 'hour',
                'beginning', 'start', 'end', 'middle', 'later', 'earlier', 'after', 'before',
                'around', 'approximately', 'roughly', 'about', 'between', 'from', 'to', 'until'
            ],
            'time_units': [
                'seconds?', 'secs?', 'minutes?', 'mins?', 'hours?', 'hrs?'
            ],
            'temporal_phrases': [
                'at this point', 'at that moment', 'in the beginning', 'at the end',
                'halfway through', 'later in the video', 'earlier in the video'
            ]
        }
        
        # Visual query keywords
        self.visual_keywords = {
            'visual_elements': [
                'image', 'picture', 'chart', 'graph', 'diagram', 'figure', 'illustration',
                'screenshot', 'frame', 'visual', 'slide', 'presentation', 'screen',
                'display', 'shown', 'displayed', 'appears', 'visible', 'see', 'look',
                'view', 'scene', 'shot', 'drawing', 'sketch', 'graphic', 'visualization'
            ],
            'visual_descriptors': [
                'color', 'red', 'blue', 'green', 'yellow', 'white', 'black',
                'bright', 'dark', 'light', 'background', 'foreground',
                'left', 'right', 'top', 'bottom', 'corner', 'center', 'middle'
            ],
            'visual_content': [
                'plot', 'bar chart', 'line graph', 'pie chart', 'flowchart',
                'network diagram', 'architecture', 'model', 'structure',
                'interface', 'ui', 'gui', 'button', 'menu', 'icon', 'table',
                'matrix', 'grid', 'layout', 'design', 'pattern'
            ],
            'show_requests': [
                'show', 'display', 'find', 'locate', 'identify', 'point out',
                'highlight', 'reveal', 'demonstrate', 'exhibit', 'present'
            ]
        }
        
        # Conceptual query keywords
        self.conceptual_keywords = {
            'explanation_requests': [
                'explain', 'explanation', 'describe', 'description', 'define', 'definition',
                'what is', 'what are', 'how does', 'how do', 'how to', 'why',
                'concept', 'idea', 'theory', 'principle', 'method', 'approach',
                'technique', 'algorithm', 'process', 'procedure', 'clarify', 'elaborate'
            ],
            'learning_terms': [
                'learn', 'understand', 'comprehend', 'grasp', 'tutorial',
                'lesson', 'course', 'chapter', 'section', 'part',
                'example', 'demonstration', 'illustration', 'case study',
                'teach', 'instruction', 'guide', 'walkthrough'
            ],
            'technical_terms': [
                'function', 'method', 'class', 'variable', 'parameter',
                'argument', 'return', 'input', 'output', 'result',
                'code', 'programming', 'syntax', 'logic', 'implementation',
                'neural', 'network', 'machine learning', 'deep learning',
                'algorithm', 'optimization', 'training', 'model'
            ],
            'question_starters': [
                'what', 'how', 'why', 'when', 'where', 'which', 'who'
            ]
        }
        
        # Comprehensive query keywords
        self.comprehensive_keywords = {
            'summary_requests': [
                'summary', 'summarize', 'overview', 'recap', 'review',
                'outline', 'key points', 'main points', 'highlights',
                'important', 'crucial', 'essential', 'fundamental',
                'briefing', 'digest', 'synopsis', 'abstract'
            ],
            'general_requests': [
                'everything', 'all', 'complete', 'entire', 'whole',
                'comprehensive', 'detailed', 'thorough', 'full',
                'overall', 'general', 'broad', 'wide', 'total',
                'collectively', 'altogether', 'universally'
            ],
            'content_requests': [
                'content', 'topics', 'subjects', 'themes', 'areas',
                'covered', 'discussed', 'mentioned', 'addressed',
                'talked about', 'goes over', 'covers', 'material',
                'information', 'points', 'aspects', 'elements'
            ]
        }
    
    def _setup_temporal_patterns(self):
        """
        Setup regex patterns for extracting temporal information
        """
        self.temporal_patterns = [
            # HH:MM:SS format
            r'(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})',
            
            # MM:SS format
            r'(\d{1,2}):(\d{1,2})',
            
            # Natural language time expressions
            r'(\d+)\s*hours?\s*(?:and\s*)?(\d+)?\s*minutes?\s*(?:and\s*)?(\d+)?\s*seconds?',
            r'(\d+)\s*minutes?\s*(?:and\s*)?(\d+)?\s*seconds?',
            r'(\d+)\s*seconds?',
            r'(\d+)\s*hours?',
            r'(\d+)\s*minutes?',
            
            # "At X seconds/minutes" format
            r'at\s+(\d+)\s*seconds?',
            r'at\s+(\d+)\s*minutes?',
            r'at\s+(\d+)\s*hours?',
            
            # Approximate time expressions
            r'(?:around|about|approximately|roughly)\s+(\d+(?:\.\d+)?)\s*(?:seconds?|minutes?|hours?)',
            
            # Time ranges
            r'(?:from|between)\s+(\d+(?::\d+)?(?::\d+)?)\s+(?:to|and)\s+(\d+(?::\d+)?(?::\d+)?)',
            
            # Relative time expressions
            r'(\d+)\s*(?:seconds?|minutes?|hours?)\s+(?:in|into|from\s+the\s+start)',
            r'(\d+)\s*(?:seconds?|minutes?|hours?)\s+(?:before\s+the\s+end|from\s+the\s+end)',
        ]
        
        # Compile patterns for efficiency
        self.compiled_temporal_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.temporal_patterns]
    
    def _extract_timestamps(self, query_text: str) -> List[Dict[str, Any]]:
        """
        Extract timestamp information from query text
        
        Args:
            query_text (str): Query text to analyze
            
        Returns:
            List[Dict[str, Any]]: List of extracted timestamps with metadata
        """
        timestamps = []
        
        for i, pattern in enumerate(self.compiled_temporal_patterns):
            matches = pattern.finditer(query_text)
            
            for match in matches:
                timestamp_info = {
                    'raw_match': match.group(0),
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'pattern_index': i
                }
                
                # Parse the timestamp based on pattern type
                try:
                    if i == 0:  # HH:MM:SS format
                        groups = match.groups()
                        hours = int(groups[0]) if groups[0] else 0
                        minutes = int(groups[1])
                        seconds = int(groups[2])
                        total_seconds = hours * 3600 + minutes * 60 + seconds
                        
                        # Format consistently - if hours > 0, use HH:MM:SS, else MM:SS
                        if hours > 0:
                            formatted = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                        else:
                            formatted = f"{minutes:02d}:{seconds:02d}"
                        
                        timestamp_info.update({
                            'seconds': total_seconds,
                            'formatted': formatted,
                            'type': 'absolute'
                        })
                    
                    elif i == 1:  # MM:SS format
                        groups = match.groups()
                        minutes = int(groups[0])
                        seconds = int(groups[1])
                        total_seconds = minutes * 60 + seconds
                        timestamp_info.update({
                            'seconds': total_seconds,
                            'formatted': f"{minutes:02d}:{seconds:02d}",
                            'type': 'absolute'
                        })
                    
                    elif i in [2, 3, 4, 5, 6]:  # Natural language formats
                        groups = match.groups()
                        total_seconds = 0
                        
                        # Extract numeric values and convert to seconds
                        if i == 2:  # hours, minutes, seconds
                            hours = int(groups[0]) if groups[0] else 0
                            minutes = int(groups[1]) if groups[1] else 0
                            seconds = int(groups[2]) if groups[2] else 0
                            total_seconds = hours * 3600 + minutes * 60 + seconds
                        elif i == 3:  # minutes and seconds
                            minutes = int(groups[0])
                            seconds = int(groups[1]) if groups[1] else 0
                            total_seconds = minutes * 60 + seconds
                        elif i == 4:  # seconds only
                            total_seconds = int(groups[0])
                        elif i == 5:  # hours only
                            total_seconds = int(groups[0]) * 3600
                        elif i == 6:  # minutes only
                            total_seconds = int(groups[0]) * 60
                        
                        timestamp_info.update({
                            'seconds': total_seconds,
                            'formatted': self._format_seconds(total_seconds),
                            'type': 'natural_language'
                        })
                    
                    elif i in [7, 8, 9]:  # "At X" formats
                        value = int(match.groups()[0])
                        if i == 7:  # at X seconds
                            total_seconds = value
                        elif i == 8:  # at X minutes
                            total_seconds = value * 60
                        elif i == 9:  # at X hours
                            total_seconds = value * 3600
                        
                        timestamp_info.update({
                            'seconds': total_seconds,
                            'formatted': self._format_seconds(total_seconds),
                            'type': 'absolute'
                        })
                    
                    elif i == 10:  # Approximate time
                        value = float(match.groups()[0])
                        # Determine unit from the match
                        if 'hour' in match.group(0).lower():
                            total_seconds = value * 3600
                        elif 'minute' in match.group(0).lower():
                            total_seconds = value * 60
                        else:  # seconds
                            total_seconds = value
                        
                        timestamp_info.update({
                            'seconds': total_seconds,
                            'formatted': self._format_seconds(total_seconds),
                            'type': 'approximate',
                            'approximate': True
                        })
                    
                    # Add to results if valid
                    if timestamp_info.get('seconds', -1) >= 0:
                        timestamps.append(timestamp_info)
                
                except (ValueError, IndexError) as e:
                    self.logger.debug(f"Failed to parse timestamp from '{match.group(0)}': {str(e)}")
                    continue
        
        # Remove duplicates and sort by position
        unique_timestamps = []
        seen_positions = set()
        
        for ts in sorted(timestamps, key=lambda x: x['start_pos']):
            pos_key = (ts['start_pos'], ts['end_pos'])
            if pos_key not in seen_positions:
                unique_timestamps.append(ts)
                seen_positions.add(pos_key)
        
        return unique_timestamps
    
    def _format_seconds(self, total_seconds: float) -> str:
        """
        Format seconds into MM:SS or HH:MM:SS format (consistent with input format)
        
        Args:
            total_seconds (float): Total seconds
            
        Returns:
            str: Formatted time string
        """
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            return f"{minutes:02d}:{seconds:02d}"
    
    def _calculate_keyword_score(self, query_text: str, keyword_dict: Dict[str, List[str]]) -> float:
        """
        Calculate keyword matching score for a query type
        
        Args:
            query_text (str): Query text to analyze
            keyword_dict (Dict[str, List[str]]): Dictionary of keyword categories
            
        Returns:
            float: Normalized score between 0 and 1
        """
        query_lower = query_text.lower()
        total_matches = 0
        category_matches = {}
        
        for category, keywords in keyword_dict.items():
            category_matches[category] = 0
            
            for keyword in keywords:
                # Use regex for more flexible matching
                if keyword.endswith('?'):
                    # Handle regex patterns like 'seconds?'
                    pattern = r'\b' + keyword + r'\b'
                else:
                    # Handle exact word matching
                    pattern = r'\b' + re.escape(keyword) + r'\b'
                
                if re.search(pattern, query_lower):
                    total_matches += 1
                    category_matches[category] += 1
        
        # Calculate weighted score based on matches and query length
        query_word_count = len(query_text.split())
        
        # Base score from keyword density
        if query_word_count > 0:
            density_score = min(total_matches / query_word_count, 1.0)
        else:
            density_score = 0.0
        
        # Bonus for having matches in multiple categories
        categories_with_matches = sum(1 for count in category_matches.values() if count > 0)
        category_bonus = min(categories_with_matches * 0.1, 0.3)
        
        # Strong bonus for high-value keywords
        strong_keywords_bonus = 0.0
        if total_matches >= 2:
            strong_keywords_bonus = 0.2
        elif total_matches >= 1:
            strong_keywords_bonus = 0.1
        
        final_score = min(density_score + category_bonus + strong_keywords_bonus, 1.0)
        
        return final_score
    
    def _classify_temporal(self, query_text: str) -> QueryClassification:
        """
        Classify temporal queries
        
        Args:
            query_text (str): Query text to analyze
            
        Returns:
            QueryClassification: Classification result
        """
        # Calculate keyword score
        keyword_score = self._calculate_keyword_score(query_text, self.temporal_keywords)
        
        # Extract timestamps
        timestamps = self._extract_timestamps(query_text)
        
        # Calculate confidence based on keywords and timestamps
        timestamp_bonus = min(len(timestamps) * 0.3, 0.6)  # Up to 0.6 bonus for timestamps
        confidence = min(keyword_score + timestamp_bonus, 1.0)
        
        # Determine if there are specific time references
        has_specific_times = len(timestamps) > 0
        has_temporal_keywords = keyword_score > 0.1
        
        metadata = {
            'timestamps': timestamps,
            'has_specific_times': has_specific_times,
            'has_temporal_keywords': has_temporal_keywords,
            'keyword_score': keyword_score,
            'timestamp_count': len(timestamps)
        }
        
        reasoning = f"Temporal indicators: {keyword_score:.2f} keyword score, {len(timestamps)} timestamps found"
        
        return QueryClassification(
            query_type='temporal',
            confidence=confidence,
            metadata=metadata,
            reasoning=reasoning
        )
    
    def _classify_visual(self, query_text: str) -> QueryClassification:
        """
        Classify visual queries
        
        Args:
            query_text (str): Query text to analyze
            
        Returns:
            QueryClassification: Classification result
        """
        keyword_score = self._calculate_keyword_score(query_text, self.visual_keywords)
        
        # Look for visual question patterns
        visual_patterns = [
            r'\bshow\s+me\b',
            r'\bwhat\s+(?:does|do)\s+(?:the\s+)?(?:image|picture|chart|diagram)',
            r'\bcan\s+you\s+see\b',
            r'\bis\s+there\s+(?:a|an)\s+(?:image|picture|chart|diagram)',
            r'\bfind\s+(?:the\s+)?(?:image|picture|frame)',
            r'\bvisual(?:ly|ization)?',
            r'\bdisplay(?:ed|s)?\b'
        ]
        
        pattern_matches = 0
        for pattern in visual_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                pattern_matches += 1
        
        pattern_score = min(pattern_matches * 0.2, 0.4)
        confidence = min(keyword_score + pattern_score, 1.0)
        
        metadata = {
            'keyword_score': keyword_score,
            'pattern_matches': pattern_matches,
            'pattern_score': pattern_score,
            'has_visual_requests': pattern_matches > 0
        }
        
        reasoning = f"Visual indicators: {keyword_score:.2f} keyword score, {pattern_matches} visual patterns"
        
        return QueryClassification(
            query_type='visual',
            confidence=confidence,
            metadata=metadata,
            reasoning=reasoning
        )
    
    def _classify_conceptual(self, query_text: str) -> QueryClassification:
        """
        Classify conceptual queries
        
        Args:
            query_text (str): Query text to analyze
            
        Returns:
            QueryClassification: Classification result
        """
        keyword_score = self._calculate_keyword_score(query_text, self.conceptual_keywords)
        
        # Look for question patterns
        question_patterns = [
            r'\bwhat\s+is\b',
            r'\bwhat\s+are\b',
            r'\bhow\s+does\b',
            r'\bhow\s+do\b',
            r'\bhow\s+to\b',
            r'\bwhy\s+',
            r'\bexplain\b',
            r'\bdescribe\b',
            r'\bdefine\b',
            r'\btell\s+me\s+about\b'
        ]
        
        question_matches = 0
        for pattern in question_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                question_matches += 1
        
        question_score = min(question_matches * 0.15, 0.3)
        confidence = min(keyword_score + question_score, 1.0)
        
        metadata = {
            'keyword_score': keyword_score,
            'question_matches': question_matches,
            'question_score': question_score,
            'has_explanatory_requests': question_matches > 0
        }
        
        reasoning = f"Conceptual indicators: {keyword_score:.2f} keyword score, {question_matches} question patterns"
        
        return QueryClassification(
            query_type='conceptual',
            confidence=confidence,
            metadata=metadata,
            reasoning=reasoning
        )
    
    def _classify_comprehensive(self, query_text: str) -> QueryClassification:
        """
        Classify comprehensive queries
        
        Args:
            query_text (str): Query text to analyze
            
        Returns:
            QueryClassification: Classification result
        """
        keyword_score = self._calculate_keyword_score(query_text, self.comprehensive_keywords)
        
        # Look for comprehensive request patterns
        comprehensive_patterns = [
            r'\bsummar[yi]ze?\b',
            r'\boverview\b',
            r'\brecap\b',
            r'\bkey\s+points\b',
            r'\bmain\s+(?:points|ideas|concepts)\b',
            r'\beverything\s+(?:about|in|covered)\b',
            r'\ball\s+(?:the\s+)?(?:topics|content|information)\b',
            r'\bwhat\s+(?:is\s+)?(?:covered|discussed|mentioned)\b'
        ]
        
        pattern_matches = 0
        for pattern in comprehensive_patterns:
            if re.search(pattern, query_text, re.IGNORECASE):
                pattern_matches += 1
        
        pattern_score = min(pattern_matches * 0.2, 0.4)
        
        # Check for general/broad language
        general_words = ['general', 'overall', 'complete', 'entire', 'whole', 'full', 'comprehensive']
        general_count = sum(1 for word in general_words if word in query_text.lower())
        general_score = min(general_count * 0.1, 0.2)
        
        confidence = min(keyword_score + pattern_score + general_score, 1.0)
        
        metadata = {
            'keyword_score': keyword_score,
            'pattern_matches': pattern_matches,
            'pattern_score': pattern_score,
            'general_words': general_count,
            'general_score': general_score,
            'has_summary_requests': pattern_matches > 0
        }
        
        reasoning = f"Comprehensive indicators: {keyword_score:.2f} keywords, {pattern_matches} patterns, {general_count} general terms"
        
        return QueryClassification(
            query_type='comprehensive',
            confidence=confidence,
            metadata=metadata,
            reasoning=reasoning
        )
    
    def classify_query(self, query_text: str) -> Dict[str, Any]:
        """
        Classify a user query into one of the supported types
        
        Args:
            query_text (str): The user's query text
            
        Returns:
            Dict[str, Any]: Classification result with type, confidence, and metadata
        """
        if not query_text or not query_text.strip():
            self.logger.warning("Empty query provided for classification")
            return {
                'type': 'unknown',
                'confidence': 0.0,
                'metadata': {'error': 'Empty query'},
                'reasoning': 'No query text provided'
            }
        
        query_text = query_text.strip()
        self.logger.debug(f"Classifying query: '{query_text}'")
        
        start_time = time.time()
        
        try:
            # Get classification for each type
            temporal_result = self._classify_temporal(query_text)
            visual_result = self._classify_visual(query_text)
            conceptual_result = self._classify_conceptual(query_text)
            comprehensive_result = self._classify_comprehensive(query_text)
            
            # Collect all results
            all_results = [temporal_result, visual_result, conceptual_result, comprehensive_result]
            
            # Find the best classification
            best_result = max(all_results, key=lambda x: x.confidence)
            
            # Create final result
            result = {
                'type': best_result.query_type,
                'confidence': best_result.confidence,
                'metadata': best_result.metadata,
                'reasoning': best_result.reasoning,
                'all_scores': {
                    'temporal': temporal_result.confidence,
                    'visual': visual_result.confidence,
                    'conceptual': conceptual_result.confidence,
                    'comprehensive': comprehensive_result.confidence
                },
                'processing_time': time.time() - start_time
            }
            
            # Add additional metadata for the winning type
            if best_result.query_type == 'temporal':
                result['metadata']['temporal_info'] = temporal_result.metadata
            elif best_result.query_type == 'visual':
                result['metadata']['visual_info'] = visual_result.metadata
            elif best_result.query_type == 'conceptual':
                result['metadata']['conceptual_info'] = conceptual_result.metadata
            elif best_result.query_type == 'comprehensive':
                result['metadata']['comprehensive_info'] = comprehensive_result.metadata
            
            self.logger.info(f"Query classified as '{best_result.query_type}' with confidence {best_result.confidence:.3f}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to classify query: {str(e)}")
            return {
                'type': 'error',
                'confidence': 0.0,
                'metadata': {'error': str(e)},
                'reasoning': f'Classification failed: {str(e)}'
            }
    
    def get_classification_info(self) -> Dict[str, Any]:
        """
        Get information about the classifier and its capabilities
        
        Returns:
            Dict[str, Any]: Classifier information
        """
        return {
            'supported_types': ['temporal', 'visual', 'conceptual', 'comprehensive'],
            'features': {
                'temporal': 'Extracts timestamps and time references',
                'visual': 'Identifies requests for images, charts, diagrams',
                'conceptual': 'Detects explanation and learning requests',
                'comprehensive': 'Finds summary and overview requests'
            },
            'temporal_patterns': len(self.temporal_patterns),
            'keyword_categories': {
                'temporal': len(self.temporal_keywords),
                'visual': len(self.visual_keywords),
                'conceptual': len(self.conceptual_keywords),
                'comprehensive': len(self.comprehensive_keywords)
            }
        }

# Example usage and testing
# Main function commented out - this module should be imported only
if __name__ == "__main__":
    print("This module should be imported, not run directly")
    print("Use process_video.py for video processing and Q_and_A.py for queries")
