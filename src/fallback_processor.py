#!/usr/bin/env python3
"""
フォールバック機能を持つ処理クラス
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from .base_processor import BaseTranscriber, BaseSummarizer
from .processor_factory import ProcessorFactory
from .remote_processor import RemoteProcessor
from .logger import get_logger


class FallbackTranscriber(BaseTranscriber):
    """フォールバック機能を持つ文字起こしクラス"""
    
    def __init__(
        self,
        primary_config: Dict[str, Any],
        fallback_configs: Optional[List[Dict[str, Any]]] = None,
        ssh_fallback_hosts: Optional[List[Dict[str, str]]] = None,
        remote_fallback_models: Optional[List[Dict[str, Any]]] = None
    ):
        super().__init__()
        self.primary_config = primary_config
        self.fallback_configs = fallback_configs or []
        self.ssh_fallback_hosts = ssh_fallback_hosts or []
        self.remote_fallback_models = remote_fallback_models or []
        self.logger = get_logger(__name__)
        
    def transcribe(
        self,
        audio_path: Path,
        output_path: Path,
        language: str = "ja",
        **kwargs
    ) -> Optional[str]:
        # プライマリ処理
        self.logger.info(f"プライマリ処理を試行: {self.primary_config['model']}")
        try:
            transcriber = ProcessorFactory.create_transcriber(
                model_type=self.primary_config['model'],
                **self.primary_config
            )
            result = transcriber.transcribe(audio_path, output_path, language, **kwargs)
            if result:
                self.logger.info("プライマリ処理成功")
                return result
        except Exception as e:
            self.logger.warning(f"プライマリ処理失敗: {e}")
        
        # ローカルフォールバック
        for i, config in enumerate(self.fallback_configs):
            self.logger.info(f"フォールバック処理 {i+1}/{len(self.fallback_configs)} を試行: {config['model']}")
            try:
                transcriber = ProcessorFactory.create_transcriber(
                    model_type=config['model'],
                    **config
                )
                result = transcriber.transcribe(audio_path, output_path, language, **kwargs)
                if result:
                    self.logger.info(f"フォールバック処理 {i+1} 成功")
                    return result
            except Exception as e:
                self.logger.warning(f"フォールバック処理 {i+1} 失敗: {e}")
        
        # SSHフォールバック
        if self.ssh_fallback_hosts:
            return self._try_ssh_fallback(audio_path, output_path, language, **kwargs)
        
        self.logger.error("すべての処理方法が失敗しました")
        return None
    
    def _try_ssh_fallback(
        self,
        audio_path: Path,
        output_path: Path,
        language: str,
        **kwargs
    ) -> Optional[str]:
        original_env = {}
        env_vars = ['REMOTE_HOSTNAME', 'REMOTE_PORT']
        for var in env_vars:
            original_env[var] = os.environ.get(var)
        
        try:
            for i, host_config in enumerate(self.ssh_fallback_hosts):
                self.logger.info(f"SSHフォールバック {i+1}/{len(self.ssh_fallback_hosts)} を試行: {host_config['hostname']}")
                
                os.environ['REMOTE_HOSTNAME'] = host_config['hostname']
                os.environ['REMOTE_PORT'] = str(host_config.get('port', 22))
                
                try:
                    remote_processor = RemoteProcessor()
                    if remote_processor.connect():
                        # リモートでフォールバックモデルを試行
                        models_to_try = self.remote_fallback_models if self.remote_fallback_models else [{"model": "whisper", "model_name": "base"}]
                        
                        for j, remote_model in enumerate(models_to_try):
                            self.logger.info(f"  リモートモデル {j+1}/{len(models_to_try)} を試行: {remote_model['model']}")
                            try:
                                model_name = remote_model.get('model_name', 'base') if remote_model['model'] == 'whisper' else remote_model['model']
                                
                                result_path, _ = remote_processor.process_audio_remote(
                                    audio_file=audio_path,
                                    model_name=model_name,
                                    language=language,
                                    enable_speaker_diarization=kwargs.get('enable_speaker_diarization', False)
                                )
                                
                                if result_path and result_path.exists():
                                    text = result_path.read_text(encoding='utf-8')
                                    output_path.write_text(text, encoding='utf-8')
                                    self.logger.info(f"SSHフォールバック {i+1} 成功")
                                    remote_processor.disconnect()
                                    return text
                            except Exception as e:
                                self.logger.warning(f"  リモートモデル {j+1} 失敗: {e}")
                                
                        remote_processor.disconnect()
                            
                except Exception as e:
                    self.logger.warning(f"SSHフォールバック {i+1} 失敗: {e}")
                    
        finally:
            for var, value in original_env.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value
                    
        return None


class FallbackSummarizer(BaseSummarizer):
    """フォールバック機能を持つ要約クラス"""
    
    def __init__(
        self,
        primary_config: Dict[str, Any],
        fallback_configs: Optional[List[Dict[str, Any]]] = None,
        ssh_fallback_hosts: Optional[List[Dict[str, str]]] = None,
        remote_fallback_models: Optional[List[Dict[str, Any]]] = None
    ):
        super().__init__()
        self.primary_config = primary_config
        self.fallback_configs = fallback_configs or []
        self.ssh_fallback_hosts = ssh_fallback_hosts or []
        self.remote_fallback_models = remote_fallback_models or []
        self.logger = get_logger(__name__)
        
    def summarize(
        self,
        transcript_path: Path,
        output_path: Path,
        context: Optional[str] = None,
        **kwargs
    ) -> bool:
        # プライマリ処理
        self.logger.info(f"プライマリ処理を試行: {self.primary_config['model']}")
        try:
            summarizer = ProcessorFactory.create_summarizer(
                model_type=self.primary_config['model'],
                **self.primary_config
            )
            if summarizer.summarize(transcript_path, output_path, context, **kwargs):
                self.logger.info("プライマリ処理成功")
                return True
        except Exception as e:
            self.logger.warning(f"プライマリ処理失敗: {e}")
        
        # ローカルフォールバック
        for i, config in enumerate(self.fallback_configs):
            self.logger.info(f"フォールバック処理 {i+1}/{len(self.fallback_configs)} を試行: {config['model']}")
            try:
                summarizer = ProcessorFactory.create_summarizer(
                    model_type=config['model'],
                    **config
                )
                if summarizer.summarize(transcript_path, output_path, context, **kwargs):
                    self.logger.info(f"フォールバック処理 {i+1} 成功")
                    return True
            except Exception as e:
                self.logger.warning(f"フォールバック処理 {i+1} 失敗: {e}")
        
        # SSHフォールバック
        if self.ssh_fallback_hosts:
            return self._try_ssh_fallback(transcript_path, output_path, context, **kwargs)
        
        self.logger.error("すべての処理方法が失敗しました")
        return False
    
    def _try_ssh_fallback(
        self,
        transcript_path: Path,
        output_path: Path,
        context: Optional[str],
        **kwargs
    ) -> bool:
        original_env = {}
        env_vars = ['REMOTE_HOSTNAME', 'REMOTE_PORT']
        for var in env_vars:
            original_env[var] = os.environ.get(var)
        
        context_file = None
        if context:
            context_file = transcript_path.parent / "temp_context.txt"
            context_file.write_text(context, encoding='utf-8')
        
        try:
            for i, host_config in enumerate(self.ssh_fallback_hosts):
                self.logger.info(f"SSHフォールバック {i+1}/{len(self.ssh_fallback_hosts)} を試行: {host_config['hostname']}")
                
                os.environ['REMOTE_HOSTNAME'] = host_config['hostname']
                os.environ['REMOTE_PORT'] = str(host_config.get('port', 22))
                
                try:
                    remote_processor = RemoteProcessor()
                    if remote_processor.connect():
                        # リモートでフォールバックモデルを試行
                        models_to_try = self.remote_fallback_models if self.remote_fallback_models else [{"model": self.primary_config['model']}]
                        
                        for j, remote_model in enumerate(models_to_try):
                            self.logger.info(f"  リモートモデル {j+1}/{len(models_to_try)} を試行: {remote_model['model']}")
                            try:
                                result_path = remote_processor.process_summarization_remote(
                                    transcript_file=transcript_path,
                                    output_file=output_path,
                                    llm_model=remote_model['model'],
                                    context_file=context_file
                                )
                                
                                if result_path and result_path.exists():
                                    self.logger.info(f"SSHフォールバック {i+1} 成功")
                                    remote_processor.disconnect()
                                    return True
                            except Exception as e:
                                self.logger.warning(f"  リモートモデル {j+1} 失敗: {e}")
                                
                        remote_processor.disconnect()
                            
                except Exception as e:
                    self.logger.warning(f"SSHフォールバック {i+1} 失敗: {e}")
                    
        finally:
            for var, value in original_env.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value
                    
            if context_file and context_file.exists():
                context_file.unlink()
                
        return False