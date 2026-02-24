# runner/ImageClassifier.py

import sys,os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root= os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)
import time
import uuid as uuid_lib
import signal
import yaml
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from kafka.errors import KafkaError

from imagemodel import Qwen3VL  # <- 이미지용 Triton 모델
from imageloader import ImageLoader
from util.Log import Log

# 프로젝트 루트 경로
sys.path.append('/ailab/Projects/ImageFilter')

from runner.config import kafka_servers, max_producer_workers
# from runner.Log import Log
from runner.common import common
from manager.producer import KafkaMessageProducer
from manager.consumer import KafkaMessageConsumer


class ImageClassifier:
    """
    이미지 모더레이션 러너

    topic_type 에 따라 입출력 스펙이 달라짐.

    1) topic_type = "message"  (피드 이미지)
       - IN  topic : image_message_moderation
       - OUT topic : image_message_moderation_result
       - IN  : {"feed_seq": "...", "uuid": "..."}
       - OUT : {"feed_seq": "...", "uuid": "...", "code": "..."}

    2) topic_type = "profile"  (프로필 이미지)
       - IN  topic : image_profile_moderation
       - OUT topic : image_profile_moderation_result
       - IN  : {"uuid": "..."}
       - OUT : {"uuid": "...", "code": "..."}
    """

    def __init__(self, config_path: str='config.yaml', topic_type: str = "message"):
        
        assert topic_type in ("message", "profile"), "topic_type must be 'message' or 'profile'"

        self.running = True
        self.topic_type = topic_type
        try:
            with open(config_path, 'r',encoding='utf-8') as f:
                self.conf = yaml.safe_load(f)
        except Exception:
            config_path = '/ailab/Projects/Community/ImageModeration/config.yaml'
            with open(config_path,'r',encoding='utf-8') as f:
                self.conf = yaml.safe_load(f)

        self.kafka_servers = kafka_servers
        self.max_producer_workers = max_producer_workers

        # 토픽명 설정
        if self.topic_type == "message":
            self.consumer_topic = ["image_message_moderation"]
            self.producer_topic = "image_message_moderation_result"
        else:  # profile
            self.consumer_topic = ["image_profile_moderation"]
            self.producer_topic = "image_profile_moderation_result"

        # 로거 / 공통 유틸
        service_name = f"imagefilter_{self.topic_type}"
        self.official_topic = self.consumer_topic[0]
        self.load_log = Log(f"{self.official_topic}")
        self.logger = self.load_log.setup_logger()
        self.common_mgr = common()

        # Triton 이미지 모델 (MobileViT)
        self.model = Qwen3VL(logger=self.logger, conf=self.conf)
        
        yaml_s3 = self.conf.get('s3',{})
        self.kafka_servers = self.conf.get('kafka',{}).get('bootstrap_servers',{})
        print(yaml_s3)
        
        proc_conf = self.conf.get('processing',{})

        self.image_loader = ImageLoader(s3_conf=yaml_s3,
                                        proc_conf=proc_conf,
                                        logger=self.logger)

        # Kafka Producer / Consumer
        self.producer = KafkaMessageProducer(
            default_topic=self.producer_topic,
            bootstrap_servers=self.kafka_servers,
        )
        self.consumer = KafkaMessageConsumer(
            default_topic=self.consumer_topic,
            bootstrap_servers=self.kafka_servers,
            group_id=service_name,
        )

        # 종료 시그널 등록
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.num_workers = self.conf.get('processing',{}).get('num_workers',10)
        self.executor= ThreadPoolExecutor(max_workers=self.num_workers)

        # 초기화 체크
        if not self.producer:
            self.logger.error("kafka Producer 가 초기화 되지 않았습니다.")
            raise RuntimeError("Producer initialized Failed")
        self.logger.info(f"kafka producer initialized with topic {self.producer_topic}")

        if not self.consumer:
            self.logger.error("kafka Consumer 가 초기화 되지 않았습니다.")
            raise RuntimeError("Consumer initialized Failed")
        self.logger.info(f"kafka consumer initialized with topic {self.consumer_topic}")

    # ------------------------------------------------------------------
    # 종료 시그널 핸들러
    # ------------------------------------------------------------------
    def _signal_handler(self, signum, frame):
        self.logger.error("종료 신호 수신, 프로세스 종료 플래그 설정")
        self.running = False

    ## 병렬처리용 함수
    def process_single_image(self, row_dict:Dict) -> str:
        uuid_val = row_dict.get('uuid')
        if not uuid_val : return '99'
        
        base64_img = self.image_loader.load_process_image(
            uuid=str(uuid_val)
        )
        if base64_img:
            result= self.model.predict(base64_img)
            return str(result['code'])
        else :
            return '99'
    
    
    # ------------------------------------------------------------------
    # Kafka 결과 전송 (topic_type 에 따라 구조 다름)
    # ------------------------------------------------------------------
    def send_result_message(
        self,
        message_id: str,
        uuid: str,
        code: str,
        feed_seq: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        topic_type 에 따라 OUT 메시지 구조:

        - message:
            {"feed_seq": "...", "uuid": "...", "code": "..."}

        - profile:
            {"uuid": "...", "code": "..."}

        """
        result: Dict[str, Any] = {
            "success": False,
            "message_id": message_id,
            "error": None,
        }

        if self.topic_type == "message":
            message: Dict[str, Any] = {
                "feed_seq": feed_seq,
                "uuid": uuid,
                "code": code,
            }
        else:
            message = {
                "uuid": uuid,
                "code": code,
            }

        try:
            self.logger.info(f"[producer message] {message}")
            future = self.producer.send(
                self.producer_topic,
                key=message_id,
                value=message,
            )
            record_metadata = future.get(timeout=10)

            self.logger.info(
                f"kafka 메시지 전송 성공 | "
                f"Topic: {record_metadata.topic}, "
                f"Partition: {record_metadata.partition}, "
                f"Offset: {record_metadata.offset}"
            )
            result["success"] = True

        except KafkaError as e:
            self.logger.error(f"kafka 전송 실패 KafkaError: {e}")
            result["error"] = str(e)
        except TimeoutError as e:
            self.logger.error(f"kafka 전송 실패 TimeoutError: {e}")
            result["error"] = str(e)
        except Exception as e:
            self.logger.error(f"kafka 전송 실패 기타오류: {e}")
            result["error"] = str(e)

        return result

    def producer_format(self, message_tuple):
        """
        Common.producer_process 에 넘겨지는 콜백.

        message_tuple: (message_id, row)
          - row: DataFrame row (Series) 또는 dict 취급 가능
        """
        message_id, row = message_tuple

        data = row.get('value',row) if isinstance(row,dict) else row
        self.logger.info(f"[producer format] {row,data}")
        result_msg = {'uuid':data.get('uuid'), 'code':data.get('code')}
        if self.topic_type =='message':
            result_msg['feed_seq'] = data.get('feed_seq') or data.get('seq')

        try:
            self.logger.info(f"[producer message] {result_msg}")
            future = self.producer.send(
                self.producer_topic,
                key=message_id,
                value=result_msg
            )
            record_metadata =future.get(timeout=10)
            
            self.logger.info(
                f"kafka 메시지 전송 성공 : |"
                f"Topic : {record_metadata.topic} , "
                f"Partition : {record_metadata.partition} , "
                f"Offset : {record_metadata.offset} , "
            )
            return {'success':True}
        except KafkaError as e:
            self.logger.error(f"kafka 전송 실패 kafkaError : {e}")
            return {'success':False, 'error':str(e)}
        except Exception as e:
            self.logger.error(f"kafka 전송 실패 기타 오류 ")
            return {'success':False, 'error':str(e)}
        
    # ------------------------------------------------------------------
    # 종료 처리
    # ------------------------------------------------------------------
    def close(self):
        if self.consumer:
            try:
                self.consumer.close()
                self.logger.info("consumer 종료 완료")
            except KafkaError as e:
                self.logger.error(f"consumer 종료 중 오류: {e}")

        if self.producer:
            try:
                self.producer.close()
                self.logger.info("producer 종료 완료")
            except KafkaError as e:
                self.logger.error(f"producer 종료 중 오류: {e}")

    # ------------------------------------------------------------------
    # 메인 루프
    # ------------------------------------------------------------------
    def run(self):
        self.logger.info(f"image moderation 시작 (topic_type={self.topic_type})")

        try:
            while self.running:
                try:
                    # 1) Kafka에서 records 폴링
                    try:
                        records = self.consumer.poll(
                            timeout_ms=1000,
                            max_records=100,
                        )
                    except KafkaError as e:
                        self.logger.error(f"kafka 폴링 중 오류 발생: {e}")
                        time.sleep(1)
                        continue

                    if not records:
                        continue

                    # 2) Common.consumer_process 로 DataFrame 생성
                    try:
                        message_df: pd.DataFrame = self.common_mgr.consumer_process(
                            self.consumer,
                            self.logger,
                            records,
                        )
                    except Exception as e:
                        self.logger.error(f"consumer_process 처리 중 예외 발생: {e}")
                        continue

                    if message_df.empty:
                        continue

                    # consumer_process 결과는 보통 ["value"] 컬럼만 있음
                    # value 안에 dict(JSON)이 들어있는 형태라면 풀어서 사용
                    if "value" in message_df.columns:
                        if isinstance(message_df["value"].iloc[0], dict):
                            payload_df = pd.json_normalize(message_df["value"])
                        else:
                            # value가 이미 dict가 아니면, 사용 환경에 맞게 수정 필요
                            self.logger.error("message_df['value'] 가 dict 타입이 아닙니다.")
                            continue
                    else:
                        payload_df = message_df

                    self.logger.info(
                        f"{len(payload_df)} 개의 메시지 수신 후 모델 추론 시작"
                    )

                    # 3) 각 row별로 uuid → 이미지 로딩 → Triton 모델 추론
                    rows_to_process =[row.to_dict() for _ , row in payload_df.iterrows()]
                    code = list(self.executor.map(self.process_single_image, rows_to_process))
                    
                    payload_df['code']=code

                    # 4) 결과 Kafka 전송

                    # Common.producer_process 에 들어가는 produce_list 형식:
                    # [ (message_id, row), ... ]
                    produce_list = []
                    for _, row in payload_df.iterrows():
                    
                        msg_id = str(uuid_lib.uuid4())
                        produce_list.append((msg_id, {"value": row.to_dict()}))

                        self.common_mgr.producer_process(
                            self.logger,
                            produce_list,
                            producer_func=self.producer_format,
                        )
                        self.logger.info(
                            f"{len(produce_list)} 개의 메시지 전송 완료"
                        )


                except Exception as e:
                    self.logger.error(f"ImageClassifier 루프 중 예외 발생: {e}")
                    time.sleep(1)

        finally:
            self.close()
            self.logger.info("image moderation 종료")

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description='vLLM ImageModeration Service')
    parser.add_argument('--topic_tpe', type=str, default='message', choices=['message','profile'])
    parser.add_argument('--config', default='config.yaml')
    
    args=parser.parse_args()
    runner = ImageClassifier(config_path=args.config, topic_type=args.topic_type)
    runner.run()