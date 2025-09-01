import requests
import json
from typing import Optional, Dict, List, Any, Iterator, Union
import time

class OpenRouter:
    """OpenRouter API client similar to Ollama's interface"""
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        app_name: Optional[str] = None,
        site_url: Optional[str] = None
    ):
        """
        Initialize OpenRouter client
        
        Args:
            api_key: OpenRouter API key
            base_url: Base URL for OpenRouter API
            app_name: Your app name for identification
            site_url: Your site URL for identification
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.app_name = app_name
        self.site_url = site_url
        
        # Set up headers
        self.headers = {
            "Content-Type": "application/json",
        }
        
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"
        
        if self.app_name:
            self.headers["HTTP-Referer"] = self.site_url or "https://localhost"
            self.headers["X-Title"] = self.app_name

    def chat(
        self, 
        model: str, 
        messages: List[Dict[str, str]], 
        stream: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        min_p: Optional[float] = None,
        top_a: Optional[float] = None,
        seed: Optional[int] = None,
        logit_bias: Optional[Dict[str, float]] = None,
        logprobs: Optional[bool] = None,
        top_logprobs: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        """
        Send a chat completion request
        
        Args:
            model: Model name (e.g., 'gpt-3.5-turbo', 'claude-3-haiku')
            messages: List of message dictionaries with 'role' and 'content'
            stream: Whether to stream the response
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            repetition_penalty: Repetition penalty
            min_p: Minimum probability threshold
            top_a: Top-a sampling parameter
            seed: Random seed
            logit_bias: Logit bias adjustments
            logprobs: Whether to return log probabilities
            top_logprobs: Number of top log probabilities to return
            response_format: Response format specification
            stop: Stop sequences
            **kwargs: Additional parameters
        
        Returns:
            Response dictionary or iterator of response chunks if streaming
        """
        data = {
            "model": model,
            "messages": messages,
            "stream": stream
        }
        
        # Add optional parameters
        params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": top_k,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "repetition_penalty": repetition_penalty,
            "min_p": min_p,
            "top_a": top_a,
            "seed": seed,
            "logit_bias": logit_bias,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            "response_format": response_format,
            "stop": stop,
        }
        
        # Add non-None parameters
        for key, value in params.items():
            if value is not None:
                data[key] = value
        
        # Add any additional kwargs
        data.update(kwargs)
        
        if stream:
            return self._stream_chat(data)
        else:
            return self._chat(data)

    def _chat(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Send non-streaming chat request"""
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=data,
            timeout=60
        )
        response.raise_for_status()
        return response.json()

    def _stream_chat(self, data: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        """Send streaming chat request"""
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=data,
            stream=True,
            timeout=60
        )
        response.raise_for_status()
        
        for line in response.iter_lines(decode_unicode=True):
            if line and line.startswith("data: "):
                data_str = line[6:]  # Remove "data: " prefix
                if data_str.strip() == "[DONE]":
                    break
                try:
                    yield json.loads(data_str)
                except json.JSONDecodeError:
                    continue

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        """
        Generate text completion (convenience method)
        
        Args:
            model: Model name
            prompt: Input prompt
            system: System message (optional)
            stream: Whether to stream the response
            **kwargs: Additional parameters for chat method
        
        Returns:
            Response dictionary or iterator of response chunks if streaming
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        return self.chat(model=model, messages=messages, stream=stream, **kwargs)

    def list_models(self) -> Dict[str, Any]:
        """List available models"""
        response = requests.get(
            f"{self.base_url}/models",
            headers=self.headers,
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    def get_model(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model"""
        models_response = self.list_models()
        for model in models_response.get("data", []):
            if model.get("id") == model_name:
                return model
        raise ValueError(f"Model '{model_name}' not found")

    def get_usage(self) -> Dict[str, Any]:
        """Get usage statistics"""
        response = requests.get(
            f"{self.base_url.replace('/v1', '')}/api/v1/auth/key",
            headers=self.headers,
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    def embeddings(
        self,
        model: str,
        input_text: Union[str, List[str]],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Create embeddings
        
        Args:
            model: Embedding model name
            input_text: Text or list of texts to embed
            **kwargs: Additional parameters
        
        Returns:
            Embeddings response
        """
        data = {
            "model": model,
            "input": input_text
        }
        data.update(kwargs)
        
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers=self.headers,
            json=data,
            timeout=60
        )
        response.raise_for_status()
        return response.json()

# Convenience functions similar to Ollama
def chat(model: str, messages: List[Dict[str, str]], **kwargs):
    """Convenience function for chat completion"""
    client = OpenRouter()
    return client.chat(model=model, messages=messages, **kwargs)

def generate(model: str, prompt: str, **kwargs):
    """Convenience function for text generation"""
    client = OpenRouter()
    return client.generate(model=model, prompt=prompt, **kwargs)

def list_models():
    """Convenience function to list models"""
    client = OpenRouter()
    return client.list_models()

# Example usage
if __name__ == "__main__":
    # Initialize client
    client = OpenRouter(
        api_key="your-api-key-here",
        app_name="MyApp",
        site_url="https://myapp.com"
    )
    
    # Simple chat completion
    response = client.chat(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": "Hello, how are you?"}
        ]
    )
    print(response["choices"][0]["message"]["content"])
    
    # Streaming example
    for chunk in client.chat(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True
    ):
        if chunk["choices"][0]["delta"].get("content"):
            print(chunk["choices"][0]["delta"]["content"], end="")
    
    # Generate with system prompt
    response = client.generate(
        model="claude-3-haiku",
        prompt="Explain quantum computing",
        system="You are a helpful physics tutor",
        temperature=0.7
    )
    print(response["choices"][0]["message"]["content"])
    
    # List available models
    models = client.list_models()
    for model in models["data"]:
        print(f"Model: {model['id']}")
