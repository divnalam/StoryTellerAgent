"""
Multi-Agent Story Book Generator using Google ADK (v1.19.0+)
This system creates illustrated story books using multiple AI agents working in sequence and parallel.

Compatible with: google-adk >= 1.19.0
Python: 3.10+
"""

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from dotenv import load_dotenv
import asyncio
import json
from typing import List, Dict, Any
import uuid
import os
import time
import random

# Load environment variables from .env file
load_dotenv()

# ==================== Constants ====================
APP_NAME = "storybook_generator"
USER_ID = "storybook_user"
GEMINI_MODEL = "gemini-2.5-flash"

# Retry configuration
MAX_RETRIES = 5
BASE_DELAY = 1  # seconds
MAX_DELAY = 60  # seconds

# ==================== Retry Utilities ====================

async def retry_with_exponential_backoff(
    func,
    *args,
    max_retries=MAX_RETRIES,
    base_delay=BASE_DELAY,
    max_delay=MAX_DELAY,
    **kwargs
):
    """
    Retry a function with exponential backoff.
    
    Args:
        func: Async function to retry
        *args: Positional arguments for func
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        **kwargs: Keyword arguments for func
        
    Returns:
        Result from successful function call
        
    Raises:
        Last exception if all retries fail
    """
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            error_msg = str(e).lower()
            
            # Check if it's a retryable error (resource exhaustion, rate limit, timeout)
            is_retryable = any(keyword in error_msg for keyword in [
                'resource', 'exhausted', 'quota', 'rate limit', 
                'timeout', '429', '503', '500', 'overloaded'
            ])
            
            if not is_retryable or attempt == max_retries - 1:
                # Non-retryable error or last attempt
                print(f"❌ Error after {attempt + 1} attempts: {str(e)}")
                raise
            
            # Calculate delay with exponential backoff and jitter
            delay = min(base_delay * (2 ** attempt), max_delay)
            jitter = random.uniform(0, delay * 0.1)  # Add 0-10% jitter
            total_delay = delay + jitter
            
            print(f"⚠️  Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
            print(f"   Retrying in {total_delay:.2f} seconds...")
            await asyncio.sleep(total_delay)
    
    # Should not reach here, but just in case
    raise last_exception


# ==================== Agent 1: Story Generator ====================

story_generator_agent = LlmAgent(
    name="story_generator",
    model=GEMINI_MODEL,
    instruction="""You are a creative story writer. Generate engaging, 
    imaginative stories based on the user's prompt. The story should be suitable 
    for illustration and have a clear narrative arc. Keep the story to 300-500 words. Do 
    not use any special characters like double-quotes or newline which may interfere 
    with JSON decoding, use single-quotes instead.""",
    description="Generates a creative story based on user prompt"
)

# ==================== Agent 2: Story Segmenter ====================

story_segmenter_agent = LlmAgent(
    name="story_segmenter",
    model=GEMINI_MODEL,
    instruction="""You are an expert at dividing stories into visual segments.
    You will receive a story and must divide it into 2 segments for illustration.
    Always respond with valid JSON only, no other text. Make sure the JSON output
    does not have any speacial characters like like newline or " which 
    may interfere with JSON decoding. 
    
    Return your response as a JSON array with this structure:
    [
        {
            "segment_number": 1,
            "text": "story text for this segment",
            "image_prompt": "detailed visual description for image generation"
        }
    ]
    
    Ensure the image prompts are vivid and specific, describing characters, setting, 
    mood, and action.""",
    description="Divides story into 2 segments for illustration"
)

# ==================== Agent 3: Image Generator (MCP-based) ====================

class ImageGeneratorAgent:
    """
    Custom class that generates images using imagegen-mcp server.
    
    GitHub: https://github.com/writingmate/imagegen-mcp
    """
    
    def __init__(self):
        self.mcp_initialized = False
        self.server_params = None
        self.mcp_tools = None
    
    async def initialize_mcp(self):
        """Initialize the MCP client connection to imagegen-mcp server."""
        if self.mcp_initialized:
            return
        
        try:
            from mcp import StdioServerParameters
            
            # Get API keys from environment variables
            replicate_token = os.getenv("REPLICATE_API_TOKEN", "")
            google_api_key = os.getenv("GOOGLE_API_KEY", "")
            together_key = os.getenv("TOGETHER_API_KEY", "")
            
            if not replicate_token and not together_key:
                print("⚠️  No API keys found in environment variables.")
                print("   Please set REPLICATE_API_TOKEN or TOGETHER_API_KEY in .env file")
                print("   Falling back to placeholder mode")
                self.mcp_initialized = False
                return
            
            # Configure the imagegen-mcp server with environment variables
            self.server_params = StdioServerParameters(
                command="npx",
                args=["-y", "imagegen-mcp-server"],
                env={
                    "REPLICATE_API_TOKEN": replicate_token,
                    "GOOGLE_API_KEY": google_api_key
#                    "TOGETHER_API_KEY": together_key,
                }
            )
            
            # Create the MCP tools object for reuse
            self.mcp_tools = {
                "server_params": self.server_params,
                "REPLICATE_API_TOKEN": replicate_token,
#                "together_api_key": together_key
            }
            
            self.mcp_initialized = True
            print("✅ MCP client initialized for imagegen-mcp")
            if replicate_token:
                print("   ✓ Replicate API key loaded")
            if together_key:
                print("   ✓ Together AI API key loaded")
            
        except ImportError:
            print("⚠️  MCP SDK not installed. Install with: pip install mcp")
            print("   Falling back to placeholder mode")
            self.mcp_initialized = False
    
    async def generate_image(self, image_prompt: str, segment_number: int) -> Dict[str, Any]:
        """
        Generate an image for a story segment using imagegen-mcp with retry logic.
        
        Args:
            image_prompt: The visual description for image generation
            segment_number: The segment number for tracking
            
        Returns:
            Dictionary with image data/URL and metadata
        """
        print(f"🎨 Image Generator: Generating image for segment {segment_number}...")
        
        await self.initialize_mcp()
        
        if not self.mcp_initialized:
            # Fallback to placeholder
            print(f"⚠️  Using placeholder mode for segment {segment_number}")
            await asyncio.sleep(1)
            return {
                "segment_number": segment_number,
                "image_prompt": image_prompt,
                "image_url": f"https://placeholder.com/story_segment_{segment_number}.png",
                "status": "placeholder"
            }
        
        time.sleep(random.uniform(60, 120))
        # Use retry wrapper for the actual image generation
        return await retry_with_exponential_backoff(
            self._generate_image_internal,
            image_prompt,
            segment_number
        )
    
    async def _generate_image_internal(self, image_prompt: str, segment_number: int) -> Dict[str, Any]:
        """Internal method for actual image generation (wrapped with retry)."""
        from mcp.client.stdio import stdio_client
        from mcp import ClientSession
        
        try:
            async with stdio_client(self.server_params) as (read, write):
                try:
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                
                        # Call the generate_image tool
                        result = await session.call_tool(
                            "image.generate.replicate",
                            arguments={
                                "prompt": image_prompt,
                               "model": "bytedance/seedream-4",
                                "width": 1024,
                                "height": 768,
                                "num_outputs": 1
                            }
                        )
                        
                         # Parse result - imagegen-mcp returns base64 image data
                        image_base64 = None
                        image_url = None
                        text_response = ""
                        
                        if result.content:
                            for content_item in result.content:
                                # Check for image content (base64 data)
                                if hasattr(content_item, 'type') and content_item.type == "image":
                                    # This is the base64 image data
                                    image_base64 = content_item.data
                                    print(f"   📸 Received base64 image data ({len(image_base64)} chars)")
                                
                                # Check for text content (may contain file path or URL)
                                elif hasattr(content_item, 'type') and content_item.type == "text":
                                    text_response = content_item.text
                                    # Check if text contains a URL
                                    if text_response and text_response.startswith('http'):
                                        image_url = text_response
                                
                                # Fallback: check for 'text' attribute directly
                                elif hasattr(content_item, 'text'):
                                    text_response = content_item.text
                                    if text_response and text_response.startswith('http'):
                                        image_url = text_response
                                
                                # Fallback: check for 'data' attribute
                                elif hasattr(content_item, 'data') and not image_base64:
                                    image_base64 = content_item.data
                        
                        # Save base64 to file if we have it
                        saved_path = None
                        if image_base64:
                            try:
                                # Create output directory if it doesn't exist
                                import os
                                output_dir = "story_images"
                                os.makedirs(output_dir, exist_ok=True)
                                
                                # Save base64 image to file
                                filename = f"segment_{segment_number}.png"
                                filepath = os.path.join(output_dir, filename)
                                
                                # Decode and save
                                image_bytes = base64.b64decode(image_base64)
                                with open(filepath, 'wb') as f:
                                    f.write(image_bytes)
                                
                                saved_path = filepath
                                print(f"   💾 Saved image to: {saved_path}")
                            except Exception as save_error:
                                print(f"   ⚠️  Could not save image: {str(save_error)}")
                        
                        print(f"✅ Image generated for segment {segment_number}")
                        return {
                            "segment_number": segment_number,
                            "image_prompt": image_prompt,
                            "image_url": image_url,
                            "image_base64": image_base64,
                            "saved_path": saved_path,
                            "text_response": text_response,
                            "status": "generated",
                            "model": "flux-schnell"
                        }

                except* Exception as eg:
                    # Handle ExceptionGroup by extracting the first real exception
                    if hasattr(eg, 'exceptions') and eg.exceptions:
                        raise eg.exceptions[0]
                    raise
        except ExceptionGroup as eg:
            # Handle outer ExceptionGroup
            if eg.exceptions:
                raise eg.exceptions[0]
            raise
        except Exception as e:
            # Re-raise for retry logic
            raise


# ==================== Agent 4: Parallel Story Images Generator ====================

async def generate_all_images_parallel(segments: List[Dict[str, str]], image_gen: ImageGeneratorAgent) -> List[Dict[str, Any]]:
    """
    Generate images for all segments in parallel.
    
    Args:
        segments: List of story segments with image prompts
        image_gen: ImageGeneratorAgent instance
        
    Returns:
        List of image generation results
    """
    print("🔄 Story Images Generator: Starting parallel image generation...")
    
    # Create parallel tasks
    tasks = [
        image_gen.generate_image(
            image_prompt=segment["image_prompt"],
            segment_number=segment["segment_number"]
        )
        for segment in segments
    ]
    
    # Execute in parallel
    image_results = await asyncio.gather(*tasks)
    
    print(f"✅ All {len(image_results)} images generated in parallel")
    return image_results


async def run_agent_with_retry(runner, user_id, session_id, content):
    """
    Run an agent with retry logic for resource exhaustion errors.
    
    Args:
        runner: The Runner instance
        user_id: User ID for the session
        session_id: Session ID
        content: Message content to send
        
    Returns:
        Accumulated text from all events
    """
    async def _run_agent():
        accumulated_text = ""
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        accumulated_text += part.text
        return accumulated_text
    
    return await retry_with_exponential_backoff(_run_agent)


# ==================== Agent 5: Story Book Generator (Orchestrator) ====================

async def create_story_book(user_prompt: str) -> List[Dict[str, Any]]:
    """
    Orchestrates the entire story book creation process using Runner.
    Sequence: story_generator -> story_segmenter -> parallel image generation
    
    Args:
        user_prompt: The user's story request
        
    Returns:
        Complete story book with paired text and images
    """
    print("📚 Story Book Generator: Starting story book creation...\n")
    
    # Create session service
    session_service = InMemorySessionService()
    
    # Create unique session IDs for each agent
    story_session_id = str(uuid.uuid4())
    segment_session_id = str(uuid.uuid4())
    
    # Initialize sessions
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=story_session_id
    )
    
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=segment_session_id
    )
    
    # Initialize image generator
    image_generator = ImageGeneratorAgent()
    
    # Step 1: Generate the story using Runner with retry
    print("🎭 Story Generator Agent: Creating story...")
    story_runner = Runner(
        agent=story_generator_agent,
        app_name=APP_NAME,
        session_service=session_service
    )
    
    story_content = types.Content(
        role="user",
        parts=[types.Part(text=user_prompt)]
    )
    
    story = await run_agent_with_retry(story_runner, USER_ID, story_session_id, story_content)
    print(f"✅ Story generated ({len(story)} characters)\n")
    print(story)
    print("\n" + "=" * 70)
    
    # Step 2: Segment the story using Runner with retry
    print("✂️  Story Segmenter Agent: Dividing story into segments...")
    segmenter_runner = Runner(
        agent=story_segmenter_agent,
        app_name=APP_NAME,
        session_service=session_service
    )
    
    segment_prompt = f"Divide this story into 5-6 illustrated segments:\n\n{story}"
    segment_content = types.Content(
        role="user",
        parts=[types.Part(text=segment_prompt)]
    )
    
    segment_output = await run_agent_with_retry(segmenter_runner, USER_ID, segment_session_id, segment_content)
    
    print(segment_output)
    print("=" * 70)
    # Parse JSON output
    if segment_output[0:3] == "```":
        segment_output = segment_output[7:-3]
    segments = json.loads(segment_output.replace("\n", ""))
    print(f"✅ Story divided into {len(segments)} segments\n")
    
    # Step 3: Generate images in parallel
    images = await generate_all_images_parallel(segments, image_generator)
    print()
    
    # Step 4: Combine segments with images
    story_book = []
    for segment in segments:
        matching_image = next(
            (img for img in images if img["segment_number"] == segment["segment_number"]),
            None
        )
        
        story_book.append({
            "page_number": segment["segment_number"],
            "text": segment["text"],
            "image_prompt": segment["image_prompt"],
            "image_url": matching_image["image_url"] if matching_image else None,
            "image_base64": matching_image.get("image_base64") if matching_image else None,
            "saved_path": matching_image.get("saved_path") if matching_image else None,
            "image_data": matching_image
        })

    print("✅ Story book creation complete!")
    return story_book


# ==================== Main Execution ====================

async def main():
    """Main function to demonstrate the multi-agent story book generation."""
    
    # Example user prompt
    user_prompt = """"Create a children's story about a little bunny who realizes the
     importance of honesty."""
    
    print("=" * 70)
    print("MULTI-AGENT STORY BOOK GENERATOR")
    print("=" * 70)
    print(f"\nUser Prompt: {user_prompt}\n")
    print("=" * 70)
    print()
    
    # Generate the story book
    story_book = await create_story_book(user_prompt)
    
    # Display results
    print("\n" + "=" * 70)
    print("STORY BOOK RESULTS")
    print("=" * 70)
    
    for page in story_book:
        print(f"\n📖 Page {page['page_number']}:")
        print(f"   Text: {page['text'][:100]}...")
        print(f"   Image: {page['image_url']}")
        print()
    
    # Save to JSON file
    with open("story_book.json", "w") as f:
        json.dump(story_book, f, indent=2)
    
    print("💾 Story book saved to 'story_book.json'")


# ==================== Entry Point ====================

if __name__ == "__main__":
    asyncio.run(main())


"""
SETUP INSTRUCTIONS:
===================

1. Install required packages:
   pip install google-adk>=1.19.0
   pip install mcp
   pip install python-dotenv
   
   Requirements:
   - Python 3.10 or higher
   - google-adk version 1.19.0+

2. Create a .env file in the same directory as your script:
   
   # .env file contents:
   GOOGLE_API_KEY=your_google_api_key_here
   REPLICATE_API_TOKEN=your_replicate_token_here
   TOGETHER_API_KEY=your_together_api_key_here
   
   Note: You need at least one image generation API key (REPLICATE_API_TOKEN or TOGETHER_API_KEY)

3. Get API keys:
   
   a) Google API Key (required):
      Get from: https://aistudio.google.com/apikey
   
   b) Replicate API Token (for FLUX models):
      Get from: https://replicate.com/account/api-tokens
      
   c) Together AI API Key (alternative):
      Get from: https://api.together.xyz/settings/api-keys

4. Set up imagegen-mcp:
   
   a) Install Node.js from https://nodejs.org/
   
   b) The imagegen-mcp server will be automatically installed via npx
      when the script runs

5. Run the script:
   python storybook_generator.py
   
   The script will automatically:
   - Load environment variables from .env file
   - Initialize MCP tools with your API keys
   - Generate the story and images

ARCHITECTURE:
=============

Runner + LlmAgent (story_generator)
    ↓
Runner + LlmAgent (story_segmenter)
    ↓
Parallel Image Generation (asyncio.gather)
    ↓
    ├─→ ImageGeneratorAgent.generate_image() - Segment 1
    ├─→ ImageGeneratorAgent.generate_image() - Segment 2
    ├─→ ImageGeneratorAgent.generate_image() - Segment 3
    ├─→ ImageGeneratorAgent.generate_image() - Segment 4
    ├─→ ImageGeneratorAgent.generate_image() - Segment 5
    └─→ ImageGeneratorAgent.generate_image() - Segment 6
    ↓
create_story_book() - Orchestrates all steps sequentially

KEY CONCEPTS:
=============

1. Runner Pattern:
   - Each LlmAgent needs a Runner to execute
   - Runner manages the event loop and session state
   - runner.run_async() returns an async generator of Events

2. Event Processing:
   - async for event in runner.run_async(...): 
   - Events contain content with parts (text, function calls, etc.)
   - Accumulate text from all events to get complete response

3. Session Management:
   - Each agent interaction needs a session
   - InMemorySessionService manages session state
   - Unique session_id for each conversation context

4. Content Format:
   - User messages must be wrapped in types.Content
   - Content contains role and parts (types.Part)
   - This is the correct format for new_message parameter

API REFERENCE:
==============

Key ADK APIs used (v1.19.0):
- LlmAgent(name, model, instruction, description, response_mime_type)
- Runner(agent, app_name, session_service)
- runner.run_async(user_id, session_id, new_message) -> AsyncGenerator[Event]
- InMemorySessionService() for session management
- types.Content(role, parts) for message formatting

Documentation: https://google.github.io/adk-docs/
GitHub: https://github.com/google/adk-python
PyPI: https://pypi.org/project/google-adk/
"""