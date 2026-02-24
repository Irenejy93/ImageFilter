import os
from tkinter import E, SE
from webbrowser import get
from PIL import Image
import io
import yaml
import boto3

def get_metadat(s3_client, bucket, key):
    response = s3_client.head_object(Bucket=bucket, Key=key)
    print('파일명',key)
    print(f"파일 크기 :{response['ContentLength']} bytes")
    print(f'Content-type: {response['ContentType']}')
    print(f'{"-"* 20}')
    

def get_object_list(s3_client, bucket):
    key_lists=[]
    response= s3_client.list_objects_v2(Bucket=bucket)
    for obj in response.get('Content',[]):
        key_lists.append(obj['Key'])
        print('파일명',key)
        print(f"파일 크기 :{response['ContentLength']} bytes")
        print(f'Content-type: {response['ContentType']}')
    return key_lists


ENDPOINT_URL = 'httpL//172.30.12.38.18080'
ACCESS_KEY = "E1G6AF8UQZUJTTLMR4KM"
SECRET_KEY = "Pw441sy1p7LcoNav8VvCsArgjzkt99rMyX04GTIV"


BUCKET_NAME_LIST =['imggroup-01','imggroup-02','imggroup-03','community']
FILE_PATH='./download'

s3_client = boto3.client(
    's3',
    endpoint_url = ENDPOINT_URL,
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
    verify=False
)

key_lists= get_object_list(s3_client, 'community')

import os
exists = os.listdir('Images')
os.mkdir(os.getcwd() + 'Updated_Images')
for key in key_lists:
    uuid = key.split('/')[1]
    IMAGE_PATH = os.getcwd() + '/Updated_Images'
    img_path = f'{IMAGE_PATH}/{uuid}'
    s3_client.download_file('community',key,img_path)
    
