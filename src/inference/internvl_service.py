from typing import Any, Dict
from .service import BaseInferenceClient, BaseInferenceServer


class InternVLInferenceServer(BaseInferenceServer):
    def __init__(self, policy: Any, host: str = "*", port: int = 5555, api_token: str = None):
        super().__init__(host, port, api_token)
        self.register_endpoint("get_action", policy.get_action)
        self.register_endpoint("get_modality_config", policy.get_modality_config)


class InternVLInferenceClient(BaseInferenceClient):

    def __init__(self, host: str = "localhost", port: int = 5555, api_token: str = None):
        super().__init__(host=host, port=port, api_token=api_token)

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        print(f"📞 Calling 'get_action' on server {self.host}:{self.port}")
        return self.call_endpoint("get_action", observations)