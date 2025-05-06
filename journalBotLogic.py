'''

Reflective Journal Example:

————————————————————————————————

I don’t even know how I’m supposed to feel right now. 
Part of me is proud — I’ve been showing up, doing the things, staying afloat. 
But there’s this other part that won’t stop whispering, “Is this it?” I keep waiting for something to click, for the fog to lift and show me a clear path forward, but instead I just feel stuck in this strange in-between. 
I don’t hate where I am, but I don’t love it either. 
It’s like I’m living a version of my life that looks fine from the outside, but inside I feel disconnected — like I’ve lost track of who I wanted to be. I used to have dreams that lit me up. 
Now, I’m not even sure what I want. And every time I try to get quiet and listen for answers, all I hear is more noise. 
What if I’ve outgrown the version of myself I built, but I’m too scared to start over? 
What if I never find that spark again?

————————————————————————————————

Creative Writing Example:

————————————————————————————————

She hadn’t planned to return to the old house by the lake — not after all these years, not after everything that happened that summer. 
But something about the way her dreams kept pulling her back, whispering unfinished things in the quiet hours of the night, made it impossible to ignore. 
The porch creaked under her footsteps just like it used to, and the wind still carried that faint scent of pine and memory. 
She stood at the edge of the dock, where the water mirrored the sky like glass, and clutched the letter she had never sent. 
There was a time when she believed life would unfold the way books did — clean chapters, clear turning points. 
But real life was messier, full of torn pages and scribbled margins. 
And maybe, just maybe, coming back here was the beginning of a new one.

'''





from transformers import pipeline
import spacy
from gpt4all import GPT4All # no need for internet connection / api calling. local LLMs. kinda open source LLM 

# Load models
emotionClassifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)
nlp = spacy.load("en_core_web_sm")
llm = GPT4All("nous-hermes-llama2-13b.Q4_0.gguf") #maybe try out qwen3 model??

def getEmotions(text):
    results = emotionClassifier(text)[0]
    emotions = sorted(results, key=lambda x: x['score'], reverse=True)
    return [emo for emo in emotions if emo['score'] > 0.2]

def detectCauses(text): #maybe unnecessary? find a way to build this into main code without specifically looking for key words?
    doc = nlp(text) # breaking sentence down into Doc w sents, tokens, POS, dependency trees etc
    causes = []
    for sentence in doc.sents:
        if any(token.text.lower() in ["because", "since", "as"] for token in sentence):
            causes.append(sentence.text.strip())
        elif "feel" in sentence.text.lower():
            causes.append(sentence.text.strip())
    return causes

def generateReflection(emotion, cause, text):
    prompt = f"""
You are a thoughtful, emotionally intelligent assistant helping someone understand their feelings.

They wrote the following journal entry:
"{text}"

The main emotion detected is: "{emotion}".
{"A possible reason for this feeling is: " + cause if cause else ""}

Write a brief, compassionate reflection to help them better understand or process this emotion.
Avoid repeating their exact words. Be thoughtful, gentle, and supportive.
"""
    return llm.generate(prompt, max_tokens=600)


#unused function??? we made a better one later on lol
def generateLiteraryAnalysis(text):
    prompt = f"""

You are a perceptive literary assistant helping someone with a personal piece of writing.

The writer has just written the following creative passage:
"{text}"

Use a thoughtful and curious tone and speak directly to the writer (using words like "you" or "your") to identify hidden themes, metaphors, emotional undertones, stylistic patterns, or recurring images the writer might not be consciously aware of. Offer gentle insights that could deepen their understanding of their own writing and themselves. Do not summarize the text.
Try to find ways of expanding motifs and interesting aspects of the writing and give some future ideas to develop the story.
Avoid mentioning your own role as a literary assistant or a writing coach; just speak directly and naturally to the writer.


"""
    return llm.generate(prompt, max_tokens=600)

def response(text):
    emotions = getEmotions(text)
    causes = detectCauses(text)

    if not emotions:
        return "Sorry, I couldn't detect any strong emotions, but I'm here to help you reflect."

    reflections = []
    cause = causes[0] if causes else ""

    for emo in emotions:
        label = emo['label'].lower()
        reflection = generateReflection(label, cause, text)
        reflections.append(reflection.strip())

    return "\n\n---\n\n".join(reflections)





def creativeResponse(text):
    prompt = f"""


The following is a personal piece of writing:
"{text}"

Write a thoughtful, personalized reflection that speaks directly to the writer. Identify deeper meanings, hidden themes, metaphors, emotional undertones, or recurring patterns they might not be consciously aware of.

Try to find ways of expanding motifs and interesting aspects of the writing and give some future ideas to develop the story.

Use a curious and compassionate tone. Offer subtle insights to help them reflect more deeply on their writing and themselves. Avoid summarizing. Avoid repeating their exact phrasing.

Do not mention that you are a literary assistant, and do not preface the response with any labels. Speak naturally to the writer using "you" and "your." Do not wrap the reflection in quotation marks.



"""
    return llm.generate(prompt, max_tokens=600)
    


def chooseMode():
    print("Choose a mode:")
    print("1. Reflective Journal")
    print("2. Creative Writing Insight")
    while True:
        mode = input("✍️ > Enter 1 or 2: ").strip()
        if mode in ["1", "2"]:
            return mode
        print("Please enter '1' or '2'.")

def main():
    print("🧠 Welcome to Your Reflective Journal Assistant")
    print("Choose a mode:")
    print("1. Reflective Journal")
    print("2. Creative Writing Insight")
    print("Type 'exit' to quit.\n")

    while True:
        mode = input("🔧 Mode (1 or 2) \nor 'exit' or 'quit' if you're finished: ").strip()
        if mode.lower() in ["exit", "quit"]:
            print("Goodbye. Take care. 🌿")
            break
        if mode not in ["1", "2"]:
            print("Please choose 1 or 2.\n")
            continue

        entry = input("📝 Your entry:\n> ").strip()
        if entry.lower() in ["exit", "quit"]:
            print("Goodbye. Take care. 🌿")
            break
        if not entry:
            continue

        print("\n🔍 Reflecting on your entry...\n")

        if mode == "1":
            print(response(entry))
        elif mode == "2":
            print(creativeResponse(entry))

        print("\n🌱 Ready for your next thought...\n")


if __name__ == "__main__":
    main()
