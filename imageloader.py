# image_loader.py
from dataclasses import dataclass
from email.mime import image
from shutil import ExecError
import time
import io,os
import base64
from typing import Optional,Any,Dict
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError, BotoCoreError
import yaml
from PIL import Image

class ImageLoader:
    def __init__(self, s3_conf: dict, proc_conf:dict, logger=Any, max_retries=2, backoff=0.5):
        self.logger= logger
        self.bucket = s3_conf["bucket"]
        self.key_pattern = s3_conf.get("key_pattern", "moderation/{uuid}.jpg")
        self.max_retries = max_retries
        self.max_size = proc_conf.get('resize_max_pixels',256)
        self.img_quality = proc_conf.get('img_quality',85)
        self.backoff = backoff
        
        boto_config =Config(
            max_pool_connection=50,
            retries={'max_attempts':0}
        )

        self.s3_client = boto3.client(
            "s3",
            aws_access_key_id=s3_conf["access_key"],
            aws_secret_access_key=s3_conf["secret_key"],
            endpoint_url=s3_conf.get("endpoint_url"),
            config=boto_config
        )

        print(
            f"[ImageLoader] Init S3 bucket={self.bucket}, pattern={self.key_pattern}, "
            f"endpoint={s3_conf.get('endpoint_url')}",
            flush=True,
        )

    def build_key(self, uuid, feed_seq=None):
        return self.key_pattern.format(feed_seq=feed_seq, uuid=uuid)
    
    def _get_format_info(self,key:str):
        ext = os.path.splitext(key)[1].lower()
        if ext in ('.png',):
            return "PNG", 'image/png'
        elif ext in ('.webp'):
            return 'WEBP', 'image/webp'
        else:
            return 'JPEG', 'image/jpeg'
        
    def _optimize_and_encode(self, img_bytes:bytes, image_format:str, mime_type)-> str:
        try:
            image = Image.open(io.BytesIO(img_bytes))
            
            if max(image.size)> self.max_size:
                image.thumbnail((self.max_size, self.max_size))
            
            buffer = io.BytesIO()
            final_mime = mime_type
            try:
                if image_format.upper() in ('JPEG','JPG'):
                    if image.mode in ("RGBA",'P'):
                        image = image.convert("RGB")
                        image.save(buffer, format='JPEG', quality=self.img_quality)
                else:
                    image.save(buffer, format=image_format)
            except Exception as e:
                self.logger.warning(f"[ImageLoader] save as {image_foarmat} failed. Trying PNG fallback")
                    
            if buffer.tell()==0:
                buffer = io.BytesIO()
                image.save(buffer, format='PNG')
                final_mime='image/png'
            binary_data = buffer.getvalue()
            if not binary_data:
                raise ValueError('Image Optimization Failed {0 bytes}')
            b64_str= base64.b64encode(binary_data).decode('utf-8')
            return f"data:{final_mime};base64,{b64_str}"
        
        except Exception as e:
            self.logger.error(f"[ImageLoader] image process Error {e} failed. Sending raw bytes" )
            b64_str= base64.b64encode(img_bytes).decode('utf-8')
            return f"data:{mime_type};base64,{b64_str}"
            
    def load_process_image(self, uuid:str) -> Optional[str]:
        
        key = self.build_key(uuid)
        target_format , mime_type = self._get_format_info(key)
        
        s3_path = f"s3://{self.bucket}/{key}"
        img_bytes=None
        
        for attempt in range(1, self.max_retries):
            try:
                resp = self.s3_client.get_object(Bucket=self.bucket,Key=key)
                data =resp['Body'].read()
                if data:
                    img_bytes=data
                    break
            except ClientError as e:
                err = e.response.get('Error',{}) or {}
                code= err.get('Code','')
                
                if code in ('NoSuchKey','NotFound'):
                    self.logger.error('[ImageLoader][NoSuchKey] Image not Found : {s3_path}')
                    return None
                if code =='AccessDenied':
                    self.logger.error(f"[ImageLoader]")
                    
        if not img_bytes:
            self.logger.error(f'[ImageLoader] Failed to load {s3_path}')
            return None
        
        return self._optimize_and_encode(img_bytes, target_format, mime_type)
        