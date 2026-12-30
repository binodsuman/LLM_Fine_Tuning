## Fine Tune any small existing LLM 

Step1: Download small LLM Model <br> 
Step2: Ask some query from your domain, you will get wrong respone. <br> 
Step3: Train your LLM model with your domain knowledge <br> 
Step4: Ask same query from your domain, you will correct response. <br> 
Step5: Save fine tuned LLM Model <br> 
Step6: Upload your fine tuned LLM model to Hugging Face <br> 
Step7: Download the same Model and Test <br> 
Step8: Create Space on HuggingFace and create one API Endpoint <br> 
Step9: Call your Model by API Endpoint <br> 


## Step to run in your laptop <br>
All command in terminal <br>
> git clone https://github.com/binodsuman/LLM_Fine_Tuning.git <br>
> cd LLM_Fine_Tuning/ <br>
> python3 -m venv .venv <br>
> source .venv/bin/activate <br>
> python -m pip install notebook ipykernel <br>
> jupyter notebook <br>
