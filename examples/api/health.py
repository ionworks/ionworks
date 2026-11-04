from dotenv import load_dotenv
import ionworks as iw

load_dotenv()

ionworks = iw.api.Client()

print(ionworks.health_check())
