import google.generativeai as genai
import os

os.environ["G_API_KEY"] = "AIzaSyAakIalnFN7cItTjI7SdA-VyKxGXHig7Pg"
# export API_KEY = "AIzaSyAakIalnFN7cItTjI7SdA-VyKxGXHig7Pg"

genai.configure(api_key=os.environ["G_API_KEY"])

model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content("Who the fuck are you.")
print(response.text)
