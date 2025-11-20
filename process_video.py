import sys
from integrated_processor import VideoRAGProcessor

def main():
    """Main function to process YouTube video and populate database"""
    print("Processing YouTube Video - Populating Database")
    print("=" * 60)
    
    # The YouTube URL you provided
    youtube_url = "https://www.youtube.com/watch?v=MfswBXmSPZU"
    
    try:
        # Initialize the processor (this will use the new database architecture)
        print("Initializing VideoRAGProcessor...")
        processor = VideoRAGProcessor(
            database_path="youtube_rag.db",      # New database with foreign keys
            vector_db_path="./chroma_db",        # ChromaDB for embeddings
            output_dir="./processed_videos",     # Where to store files
            log_level="INFO",                    # Logging level
            enable_visual_analysis=True         # Enable GPT-4 Vision analysis
        )
        
        print("Processor initialized successfully!")
        
        # Process the video completely
        print(f"\nProcessing video: {youtube_url}")
        print("This will:")
        print("  1. Download the video")
        print("  2. Extract audio and transcribe it")
        print("  3. Extract frames from video")
        print("  4. Create text chunks")
        print("  5. Store everything in SQL database")
        print("  6. Generate and store embeddings in ChromaDB")
        print()
        
        result = processor.process_video_complete(youtube_url)
        
        if result.success:
            print("\nVIDEO PROCESSING COMPLETED SUCCESSFULLY!")
            print(f"   Video ID: {result.video_id}")
            print(f"   Title: {result.video_metadata.get('title', 'N/A')}")
            print(f"   Processing Time: {result.processing_stats.get('processing_time_formatted', 'N/A')}")
            print(f"   Text Chunks: {result.processing_stats.get('total_chunks', 0)}")
            print(f"   Frames: {result.processing_stats.get('total_frames', 0)}")
            print(f"   Text Embeddings: {result.processing_stats.get('text_embeddings_generated', 0)}")
            print(f"   Image Embeddings: {result.processing_stats.get('image_embeddings_generated', 0)}")
            
            if result.warnings:
                print("\nWarnings:")
                for warning in result.warnings:
                    print(f"   - {warning}")
            
            # Now test a simple query
            print("\nTesting Query System...")
            test_query = "What is this video about?"
            query_result = processor.query_video(test_query, result.video_id, top_k=3)
            
            if 'error' not in query_result:
                print(f"Query worked! Found {len(query_result['results'])} results")
                print(f"   Query type: {query_result['classification']['type']}")
                print("   Sample results:")
                for i, res in enumerate(query_result['results'][:2], 1):
                    content = res.get('document', res.get('content', str(res)))
                    print(f"     {i}. {content[:80]}...")
            else:
                print(f"Query failed: {query_result['error']}")
            
        else:
            print(f"\nVIDEO PROCESSING FAILED!")
            print(f"Error: {result.error_message}")
            if result.warnings:
                print("Warnings:")
                for warning in result.warnings:
                    print(f"   - {warning}")
            
    except Exception as e:
        print(f"\nCRITICAL ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("\nDatabase population complete!")
    print("\nYou can now use q_and_a.py to query the video content.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
