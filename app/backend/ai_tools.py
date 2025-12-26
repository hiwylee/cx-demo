import json
import os
from time import sleep

import oci
from oci.generative_ai_inference.models import (
    BaseChatRequest,
    ChatDetails,
    GenericChatRequest,
    OnDemandServingMode,
    SystemMessage,
    TextContent,
    UserMessage,
)


class SpeechPipeline:
    "A class to transcribe the audio from a Video file"

    def __init__(self, config):
        oci_config = oci.config.from_file(
            config.CONFIG_FILE_PATH, profile_name=config.PROFILE_NAME
        )
        self.client = oci.ai_speech.AIServiceSpeechClient(oci_config)
        self.object_client = oci.object_storage.ObjectStorageClient(oci_config)
        self.config = config

        # Validate required config values
        if not self.config.BUCKET_NAMESPACE:
            raise ValueError("BUCKET_NAMESPACE is not configured in .config file")
        if not self.config.BUCKET_NAME:
            raise ValueError("BUCKET_NAME is not configured in .config file")
        if not self.config.COMPARTMENT_ID:
            raise ValueError("COMPARTMENT_ID is not configured in .config file")

    def check_bucket_exists(self):
        """
        Check if the configured bucket exists.
        Returns True if bucket exists, False otherwise.
        """
        try:
            self.object_client.get_bucket(
                namespace_name=self.config.BUCKET_NAMESPACE,
                bucket_name=self.config.BUCKET_NAME
            )
            print(f"[DEBUG check_bucket_exists] Bucket '{self.config.BUCKET_NAME}' exists in namespace '{self.config.BUCKET_NAMESPACE}'")
            return True
        except oci.exceptions.ServiceError as e:
            if e.status == 404:
                print(f"[ERROR check_bucket_exists] Bucket '{self.config.BUCKET_NAME}' not found in namespace '{self.config.BUCKET_NAMESPACE}'")
                return False
            else:
                print(f"[ERROR check_bucket_exists] Error checking bucket: {e.message}")
                raise

    def create_bucket_if_not_exists(self):
        """
        Create the bucket if it doesn't exist.
        Returns True if bucket was created, False if it already existed.
        """
        if self.check_bucket_exists():
            print(f"[DEBUG create_bucket_if_not_exists] Bucket already exists, skipping creation")
            return False

        try:
            print(f"[DEBUG create_bucket_if_not_exists] Creating bucket '{self.config.BUCKET_NAME}'...")
            create_bucket_details = oci.object_storage.models.CreateBucketDetails(
                name=self.config.BUCKET_NAME,
                compartment_id=self.config.COMPARTMENT_ID,
                public_access_type="NoPublicAccess"
            )
            self.object_client.create_bucket(
                namespace_name=self.config.BUCKET_NAMESPACE,
                create_bucket_details=create_bucket_details
            )
            print(f"[INFO create_bucket_if_not_exists] Successfully created bucket '{self.config.BUCKET_NAME}'")
            return True
        except oci.exceptions.ServiceError as e:
            error_msg = f"Failed to create bucket: {e.message} (Status: {e.status})"
            print(f"[ERROR create_bucket_if_not_exists] {error_msg}")
            raise RuntimeError(error_msg) from e

    def upload_file_to_object_storage(self, file_path, object_name):
        """
        Upload a file to OCI Object Storage.
        Automatically creates the bucket if it doesn't exist.
        """
        # Check if bucket exists, create if not
        if not self.check_bucket_exists():
            print(f"[INFO upload_file_to_object_storage] Bucket not found, attempting to create...")
            try:
                self.create_bucket_if_not_exists()
            except Exception as e:
                error_msg = (
                    f"Bucket '{self.config.BUCKET_NAME}' does not exist and could not be created.\n"
                    f"Error: {str(e)}\n"
                    f"Please create the bucket manually or check your permissions."
                )
                raise RuntimeError(error_msg) from e

        try:
            with open(file_path, "rb") as f:
                response = self.object_client.put_object(
                    namespace_name=self.config.BUCKET_NAMESPACE,
                    bucket_name=self.config.BUCKET_NAME,
                    object_name=object_name,
                    put_object_body=f,
                )
            print(f"[DEBUG upload_file_to_object_storage] Upload complete: {object_name}")
            return response
        except oci.exceptions.ServiceError as e:
            error_msg = f"Failed to upload file to bucket: {e.message} (Status: {e.status})"
            print(f"[ERROR upload_file_to_object_storage] {error_msg}")
            raise RuntimeError(error_msg) from e

    def get_transcription(
        self,
        audio_file,
        model_type,
        whisper_prompt=None,
        diarization=True,
        number_of_speakers=None,
    ):
        print(f"[DEBUG get_transcription] Audio file: {audio_file}")
        print(f"[DEBUG get_transcription] Model type: {model_type}")
        print(f"[DEBUG get_transcription] File size: {os.path.getsize(audio_file)} bytes")

        object_name = os.path.join(
            self.config.BUCKET_FILE_PREFIX, os.path.basename(audio_file)
        )
        print(f"[DEBUG get_transcription] Object name in bucket: {object_name}")
        _ = self.upload_file_to_object_storage(audio_file, object_name)

        # Getting video file input location
        object_location_1 = oci.ai_speech.models.ObjectLocation(
            namespace_name=self.config.BUCKET_NAMESPACE,
            bucket_name=self.config.BUCKET_NAME,
            object_names=[object_name],
        )
        input_location = oci.ai_speech.models.ObjectListInlineInputLocation(
            location_type="OBJECT_LIST_INLINE_INPUT_LOCATION",
            object_locations=[object_location_1],
        )

        # Creating output location
        output_location = oci.ai_speech.models.OutputLocation(
            namespace_name=self.config.BUCKET_NAMESPACE,
            bucket_name=self.config.BUCKET_NAME,
            prefix=self.config.SPEECH_BUCKET_OUTPUT_PREFIX,
        )

        ## Speech Model and configuration:
        model_config = oci.ai_speech.models.TranscriptionModelDetails()

        if model_type == "Oracle":
            model_config.model_type = "ORACLE"
            model_config.domain = "GENERIC"
            model_config.language_code = "ko-KR"
        else:
            #model_config.model_type =   "WHISPER_LARGE_V3T"
            model_config.model_type = "WHISPER_MEDIUM" #  "WHISPER_LARGE_V3T"
            
            model_config.domain = "GENERIC"
            model_config.language_code = "ko"

        transcription_settings = oci.ai_speech.models.TranscriptionSettings(
            diarization=oci.ai_speech.models.Diarization(
                is_diarization_enabled=diarization,
                number_of_speakers=number_of_speakers,
            )
        )
        if model_type == "Whisper" and whisper_prompt is not None:
            transcription_settings.additional_settings = {
                "whisperPrompt": whisper_prompt  # Only valid for Whisper models.
            }

        model_config.transcription_settings = transcription_settings

        print(f"[DEBUG get_transcription] Model configuration:")
        print(f"  - Model type: {model_config.model_type}")
        print(f"  - Domain: {model_config.domain}")
        print(f"  - Language: {model_config.language_code}")
        print(f"  - Diarization enabled: {diarization}")
        print(f"  - Number of speakers: {number_of_speakers}")

        ## Create transcription job
        transcription_job = self.client.create_transcription_job(
            create_transcription_job_details=oci.ai_speech.models.CreateTranscriptionJobDetails(
                compartment_id=self.config.COMPARTMENT_ID,
                input_location=input_location,
                output_location=output_location,
                model_details=model_config,
            )
        )
        job_id = transcription_job.data.id
        seconds = 0
        while (
            transcription_job.data.lifecycle_state == "IN_PROGRESS"
            or transcription_job.data.lifecycle_state == "ACCEPTED"
        ):
            print(
                f"Job {job_id} is IN_PROGRESS for {str(seconds)} seconds, progress: {transcription_job.data.percent_complete}"
            )
            sleep(2)
            seconds += 2
            transcription_job = self.client.get_transcription_job(
                transcription_job_id=job_id
            )

        print(f"Job {job_id} is in {transcription_job.data.lifecycle_state} state.")
        if transcription_job.data.lifecycle_state == "FAILED":
            # Get failure details
            error_message = f"Transcription job {job_id} failed."
            if hasattr(transcription_job.data, 'lifecycle_details'):
                error_message += f"\nDetails: {transcription_job.data.lifecycle_details}"
            print(f"[ERROR] {error_message}")
            raise RuntimeError(error_message)

        # Getting response from object storage
        list_response = self.object_client.list_objects(
            namespace_name=transcription_job.data.output_location.namespace_name,
            bucket_name=transcription_job.data.output_location.bucket_name,
            prefix=transcription_job.data.output_location.prefix,
        )
        output_object_name = list_response.data.objects[0].name
        transcription_response = self.object_client.get_object(
            output_location.namespace_name,
            output_location.bucket_name,
            output_object_name,
        )
        return transcription_response


class GenAIPipeline:
    def __init__(self, config):
        oci_config = oci.config.from_file(
            config.CONFIG_FILE_PATH, profile_name=config.PROFILE_NAME
        )
        self.generative_ai_inference_client = (
            oci.generative_ai_inference.GenerativeAiInferenceClient(
                config=oci_config,
                service_endpoint=config.ENDPOINT,
                retry_strategy=oci.retry.NoneRetryStrategy(),
                timeout=(30, 600),  # Increased: 30s connect, 600s read (10 min)
            )
        )
        self.config = config

    def get_chat_response(self, system_prompt, user_prompt, model_id):
        # ----- 1. Build messages with explicit roles (SYSTEM + USER) -----
        system_msg = SystemMessage(content=[TextContent(text=str(system_prompt))])
        user_msg = UserMessage(content=[TextContent(text=str(user_prompt))])
        messages = [system_msg, user_msg]

        # ----- 2. Configure the generic chat request to highlight model features -----
        chat_request = GenericChatRequest(
            api_format=BaseChatRequest.API_FORMAT_GENERIC,
            messages=messages,
            # generation controls
            max_tokens=128000,
            temperature=0.5,
            top_p=0.8,
            top_k=-1,
            frequency_penalty=0.0,
            presence_penalty=0.0,
        )

        # ----- 3. Wrap in ChatDetails with on-demand serving mode -----
        chat_detail = ChatDetails(
            compartment_id=self.config.COMPARTMENT_ID,
            serving_mode=OnDemandServingMode(model_id=model_id),
            chat_request=chat_request,
        )

        # ----- 4. Call the service and extract the assistant text -----
        response = self.generative_ai_inference_client.chat(chat_detail)

        chat_response = response.data.chat_response
        first_choice = chat_response.choices[0]
        first_content = first_choice.message.content[0]
        json_text = first_content.text.strip()
        json_parsed = json.loads(json_text)

        return json_parsed


def post_process_trans(transcription_response, diarization=True):
    # Validate response object
    if not hasattr(transcription_response, 'data'):
        raise ValueError(f"Invalid transcription response: expected object with 'data' attribute, got {type(transcription_response)}")

    object_content_bytes = transcription_response.data.content  # this is in bytes
    object_content_str = object_content_bytes.decode("utf-8")

    transcription_json = json.loads(object_content_str)
    if diarization:
        speakers_list = arrange_text_by_speaker(
            transcription_json["transcriptions"][0]["tokens"]
        )
    else:
        speakers_list = []
    transcriptions = transcription_json.get("transcriptions", [])
    text_trans = "\n".join([trans["transcription"] for trans in transcriptions])
    return text_trans, speakers_list


def arrange_text_by_speaker(transcription_tokens):
    speakers_list = []
    current_speaker = transcription_tokens[0]["speakerIndex"]
    current_dict = {"speaker_id": current_speaker, "speaker_text": ""}
    for tok in transcription_tokens:
        tok_speaker = tok["speakerIndex"]
        tok_text = tok["token"]
        if tok_speaker == current_speaker:
            current_dict["speaker_text"] = current_dict["speaker_text"] + " " + tok_text
        else:
            # change of speaker
            speakers_list.append(current_dict)
            current_speaker = tok_speaker
            current_dict = {"speaker_id": tok_speaker, "speaker_text": tok_text}

    speakers_list.append(current_dict)
    return speakers_list
