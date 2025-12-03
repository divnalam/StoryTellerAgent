"""
Multi-Agent Story Book Generator using Google ADK (v1.19.0+)
This system creates illustrated story books using multiple AI agents working in sequence and parallel.

Compatible with: google-adk >= 1.19.0
Python: 3.10+
"""

from google.adk.agents import Agent, LlmAgent
import asyncio
import json
from typing import List, Dict, Any
from dotenv import load_dotenv
import os

load_dotenv()
# ==================== Tool Functions ====================

def create_segment_prompt(story: str) -> str:
    """Create a prompt for story segmentation."""
    return f"""Divide this story into 5-6 parts, where each part represents a key scene that 
can be illustrated. For each segment, provide:
1. The story text for that segment
2. A detailed image generation prompt describing the visual scene

Return your response as a JSON array with this structure:
[
    {{
        "segment_number": 1,
        "text": "story text for this segment",
        "image_prompt": "detailed visual description for image generation"
    }},
    ...
]

Ensure the image prompts are vivid and specific, describing characters, setting, 
mood, and action.

Story to segment:
{story}"""


# ==================== Agent 3: Image Generator (MCP-based) ====================

class ImageGeneratorAgent:
    """
    Custom class that generates images using imagegen-mcp server.
    
    This connects to the imagegen-mcp server which provides multiple
    image generation backends including FLUX, Together AI, and others.
    
    GitHub: https://github.com/writingmate/imagegen-mcp
    """
    
    def __init__(self):
        self.mcp_initialized = False
        self.server_params = None
    
    async def initialize_mcp(self):
        """Initialize the MCP client connection to imagegen-mcp server."""
        if self.mcp_initialized:
            return
        
        try:
            from mcp import StdioServerParameters
            
            # Configure the imagegen-mcp server
            self.server_params = StdioServerParameters(
                command="npx",
                args=["-y", "imagegen-mcp"],
                env={
                    # Add your API keys as environment variables
                    "REPLICATE_API_TOKEN": os.getenv("REPLICATE_API_KEY")
                }
            )
            
            self.mcp_initialized = True
            print("✅ MCP client initialized for imagegen-mcp")
            
        except ImportError:
            print("⚠️  MCP SDK not installed. Install with: pip install mcp")
            print("   Falling back to placeholder mode")
            self.mcp_initialized = False
    
    async def generate_image(self, image_prompt: str, segment_number: int) -> Dict[str, Any]:
        """
        Generate an image for a story segment using imagegen-mcp.
        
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
        
        try:
            from mcp.client.stdio import stdio_client
            from mcp import ClientSession
            
            async with stdio_client(self.server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    
                    # Call the generate_image tool
                    result = await session.call_tool(
                        "generate_image",
                        arguments={
                            "prompt": image_prompt,
                            "model": "flux-schnell",
                            "width": 1024,
                            "height": 768,
                            "num_outputs": 1
                        }
                    )
                    
                    # Parse result
                    image_url = None
                    image_data = None
                    
                    if result.content:
                        for content_item in result.content:
                            if hasattr(content_item, 'text'):
                                response_text = content_item.text
                                if response_text.startswith('http'):
                                    image_url = response_text
                                else:
                                    image_data = response_text
                            elif hasattr(content_item, 'data'):
                                image_data = content_item.data
                    
                    print(f"✅ Image generated for segment {segment_number}")
                    return {
                        "segment_number": segment_number,
                        "image_prompt": image_prompt,
                        "image_url": image_url,
                        "image_data": image_data,
                        "status": "generated",
                        "model": "flux-schnell"
                    }
                    
        except Exception as e:
            print(f"❌ Error generating image for segment {segment_number}: {str(e)}")
            return {
                "segment_number": segment_number,
                "image_prompt": image_prompt,
                "status": "error",
                "error": str(e)
            }


# ==================== Agent 1: Story Generator ====================

story_generator = LlmAgent(
    name="story_generator",
    model="gemini-2.0-flash-exp",
    instruction="""You are a creative story writer. Generate engaging, 
    imaginative stories based on the user's prompt. The story should be suitable 
    for illustration and have a clear narrative arc. Keep the story to 300-500 words.""",
    description="Generates a creative story based on user prompt"
)


# ==================== Agent 2: Story Segmenter ====================

story_segmenter = LlmAgent(
    name="story_segmenter",
    model="gemini-2.0-flash-exp",
    instruction="""You are an expert at dividing stories into visual segments.
    You will receive a story and must divide it into 5-6 segments for illustration.
    Always respond with valid JSON only, no other text.""",
    description="Divides story into 5-6 segments for illustration",
)


# ==================== Agent 4: Story Images Generator (Parallel) ====================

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


# ==================== Agent 5: Story Book Generator (Orchestrator) ====================

async def create_story_book(user_prompt: str) -> List[Dict[str, Any]]:
    """
    Orchestrates the entire story book creation process.
    Sequence: story_generator -> story_segmenter -> parallel image generation
    
    Args:
        user_prompt: The user's story request
        
    Returns:
        Complete story book with paired text and images
    """
    print("📚 Story Book Generator: Starting story book creation...\n")
    
    # Initialize image generator
    image_generator = ImageGeneratorAgent()
    
    # Step 1: Generate the story
    print("🎭 Story Generator Agent: Creating story...")
    story_response = await story_generator.run_async(user_prompt)
    story = story_response.output
    print(f"✅ Story generated ({len(story)} characters)\n")
    
    # Step 2: Segment the story
    print("✂️  Story Segmenter Agent: Dividing story into segments...")
    segment_prompt = create_segment_prompt(story)
    segment_response = await story_segmenter.run_async(segment_prompt)
    segments = json.loads(segment_response.output)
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
            "image_data": matching_image
        })
    
    print("✅ Story book creation complete!")
    return story_book


# ==================== Main Execution ====================

async def main():
    """Main function to demonstrate the multi-agent story book generation."""
    
    # Example user prompt
    user_prompt = """Create a children's story about a little bunny who realizes that 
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
   
   Requirements:
   - Python 3.10 or higher
   - google-adk version 1.19.0+

2. Set up your Google API key:
   export GOOGLE_API_KEY="your-api-key"
   
   Or create a .env file:
   GOOGLE_API_KEY=your-api-key

3. Set up imagegen-mcp:
   
   a) Install Node.js from https://nodejs.org/
   
   b) Set up API keys for image generation:
      
      For FLUX via Replicate:
      export REPLICATE_API_TOKEN="your_replicate_api_token"
      Get token: https://replicate.com/account/api-tokens
      
      For Together AI:
      export TOGETHER_API_KEY="your_together_api_key"
      Get key: https://api.together.xyz/settings/api-keys
   
   c) Update the ImageGeneratorAgent initialization with your API keys

4. Run the script:
   python storybook_generator.py

ARCHITECTURE:
=============

LlmAgent (story_generator)
    ↓
LlmAgent (story_segmenter)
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

AGENT TYPES:
============

1. LlmAgent - ADK's built-in agent for LLM-based tasks
   - story_generator: Creates the story
   - story_segmenter: Segments story into parts

2. Custom ImageGeneratorAgent - Python class for MCP integration
   - Connects to imagegen-mcp server
   - Generates images via FLUX models

3. Async functions for orchestration:
   - generate_all_images_parallel(): Parallel image generation
   - create_story_book(): Sequential orchestrator

API REFERENCE:
==============

Key ADK APIs used (v1.19.0):
- LlmAgent(name, model, instruction, description, response_mime_type)
- agent.run_async(prompt) - Returns response with .output attribute
- Agent hierarchy via sub_agents parameter (optional)

Documentation: https://google.github.io/adk-docs/
GitHub: https://github.com/google/adk-python
PyPI: https://pypi.org/project/google-adk/
"""