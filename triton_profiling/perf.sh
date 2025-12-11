echo eg ./perf.sh llama3_ko_8b llama3_ko_8b.json
echo eg ./perf.sh whisper_large_v3_turbo whisper_large_v3_turbo_data
echo eg ./perf.sh mms_tts_kor mms_tts_kor.json


MODEL=$1
TIMESTAMP=$(date "+%y%m%d_%H%M")
echo $MODEL
perf_analyzer \
   -m $MODEL \
   -x 1 \
   -v \
   -i gRPC \
   -u localhost:10103 \
   -b 1 \
   -l 50000 \
   --concurrency-range 1:4 \
   --input-data ./input/$2 \
   -f ./results/${MODEL}_${TIMESTAMP}.csv \
   --measurement-mode count_windows \
   --percentile 85 \
   --stability-percentage 50 \
   --measurement-request-count 50
