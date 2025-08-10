import google.generativeai as genai
import os

# Enter the api key
os.environ["G_API_KEY"] = "YOUR_API_KEY"

genai.configure(api_key=os.environ["G_API_KEY"])

model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content("Who the fuck are you.")
print(response.text)
