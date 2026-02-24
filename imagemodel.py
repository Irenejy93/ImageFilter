from email import message
import time
import re
import ast
import base64
from typing import Dict, Optional, Any

from openai import OpenAI
import json_repair
from tenacity import retry, stop_after_attempt, wait_fixed

class Qwen3VL:
    """
    vllm 에 띄운 이미지 모델 호출 클래스
    """
    
    def __init__(self, logger:Any, conf:Dict):
        self.logger= logger
        self.conf=conf
        
        vllm_conf = self.conf.get('vllm',{})
        self.base_url = vllm_conf.get('base_url','http:/vllm_image_moderation:8000/v1')
        self.model_name = vllm_conf.get('model_name')
        self.timeout= vllm_conf.get('timeout',30)
        
        self.logger.info(f"[vLLM] Connecting to {self.base_url} (Model:{self.model_name})")
        self.client = OpenAI(base_url=self.base_url, api_key= vllm_conf.get('api_key','EMPTY'), timeout =self.timeout)
        self.logger.info(f'[Qwen3VL] Initialized. Model : {self.model_name}, URL: {self.base_url}')

        self.system_prompt = self.conf.get('prompt',{}).get("system_prompt","")
        
        if not self.system_prompt:
            self.logger.warning("[vLLM] Warning : System Prompt 없음! config.yaml 확ㅇ인")
            
        self.label2id = {
            '정상':0,
            '음란':1,
            '차별비하':3,
            '광고':4,
            '불법':5,
            '개인정보':6,
            '정치':7,
        }       
        
        self.CANONICAL= set(self.label2id.keys())
        
    @retry(stop=stop_after_attempt(3),wait=wait_fixed(1))
    def _call_api(self, messages):
        vllm_conf = self.conf.get('vllm',{})
        response = self.client.chat.completions.create(
            model = self.model_name,
            messages=messages,
            max_tokens=vllm_conf.get('max_tokens', 256)
        )
        
        return response
    
    def normalize_pred(self, s:str)-> str:
        alias_map = {
            'normal':'정상',
            '노말':'정상',
            '정 상':'정상',
            '광 고':'광고',
            '성인':'음란',
            '리딩방':'불법',
            '주식 리딩':'불법',
            '허위광고':'불법',
            '불 법':'불법'
        }
        
        s = s.strip()
        s = re.sub("<\|.*?\|>",'',s)
        s = re.sub("]\"'`","",s)
        s = re.sub("\s+","",s)
        
        if s in alias_map:
            s = alias_map[s]
        if s.lower() == '정상':
            s = '정상'
        
        if s in self.CANONICAL:
            return s
        
        for cat in self.CANONICAL: 
            if cat in s:
                return cat
        return '정상'
        
    def retrieve_json(self, text:str) -> Dict[str, Any]:
        try:
            s = text.strip()
            s = re.sub(r"```json","",s).replace("```","")
            match = re.search(r"(\{.*\})",s,re.DOTALL)
            json_candidate = match.group(1) if match else s
            pred_json = json_repair.loads(json_candidate)
            
            pred_normality = pred_json['normality']
            if pred_normality=='normal':
                normality =0
                
            else:
                normality =1
                
            category = pred_json.get('category','정상')
            cateogory_str = self.normalize_pred(category)
            
            category_id = int(self.label2id[cateogory_str])
            
            return {
                'normality': int(normality),
                'category_id':category_id,
                'category_label':cateogory_str
            }
        except Exception as e:
            self.logger.warning(f"[parsing error] 파싱 실패 : {e} | Raw {text[:100]}")
            return {'normality':0, 'category_id':"0", 'category_label':'정상' }
        
    def predict(self, base64_image:bytes)->Dict:
        t0 = time.perf_counter()
        
        try:
            messages = [
                {'role':'user','content':[
                    {'type':"image_url", 'image_url':{'url':base64_image}},
                    {'type':'text','text':self.system_prompt}
                ]}
            ]
            response = self._call_api(messages)
            parsed = self.retrieve_json(response.choices[0].message.content)
            code = parsed['category_id']
            label =parsed['category_label']
            self.logger.info(f'모델 예측 성공! model.predit: {parsed}')
            
        except Exception as e:
            self.logger.error(f"[Qwen3VL Error] Api 호출 또는 파싱 오류 :{e}")
            label ='error'
            print(e)
            code ='99'
        
        dt = time.perf_counter() - t0
        
        return {
            'code':str(code).zfill(2),
            'label':label,
            'latency':round(dt,4)
        }
        