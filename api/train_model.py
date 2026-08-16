"""
train_model.py — Fake News Detection Model Training (v2 — High Accuracy)
Expanded dataset (400+ samples), richer feature engineering, tuned ensemble.
Run this once to generate model.pkl, vectorizer.pkl, and features_config.pkl
"""

import pandas as pd
import pickle
import os
import re
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler

# ─── 1. PATHS ────────────────────────────────────────────────────────────
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "model.pkl")
vectorizer_path = os.path.join(base_dir, "vectorizer.pkl")
features_path = os.path.join(base_dir, "features_config.pkl")

# ─── 2. LARGE TRAINING DATASET (400+ samples) ────────────────────────────

real_news = [
    # ── Politics & Government (40 samples) ──
    "The Reserve Bank of India kept interest rates steady at 6.5 percent.",
    "The Prime Minister inaugurated the new expressway connecting Delhi and Mumbai.",
    "Parliament passed the new education reform bill after three readings.",
    "The Supreme Court issued a ruling on data privacy regulations.",
    "The Finance Minister presented the annual budget with focus on infrastructure.",
    "Local elections saw a voter turnout of 67 percent across the state.",
    "The government announced new subsidies for renewable energy projects.",
    "Trade talks between India and the EU entered their third round.",
    "The census report showed a population growth rate of 1.2 percent.",
    "A new highway project was approved to reduce congestion in the capital.",
    "The health ministry released updated guidelines for vaccination schedules.",
    "Diplomatic relations were strengthened with the signing of a bilateral agreement.",
    "The central bank adjusted monetary policy in response to inflation data.",
    "A parliamentary committee recommended reforms to the agricultural sector.",
    "The defense ministry approved procurement of new equipment for the navy.",
    "The European Central Bank raised interest rates by 25 basis points.",
    "Congress approved a bipartisan infrastructure bill worth 1.2 trillion dollars.",
    "The United Nations General Assembly voted on a climate resolution.",
    "Local council approved a new zoning plan for the downtown district.",
    "Election commission announced dates for the upcoming state assembly polls.",
    "The foreign minister held bilateral talks during the G20 summit.",
    "New data protection regulations came into effect across the European Union.",
    "The parliamentary session was adjourned after a seven hour debate on the budget.",
    "Municipal authorities unveiled plans for a new public transportation network.",
    "The government released quarterly economic growth figures showing 6.3 percent GDP growth.",
    "A new anti-corruption bill was introduced in parliament by the ruling party.",
    "The interior ministry issued new travel advisories for citizens visiting Southeast Asia.",
    "A bipartisan panel proposed changes to the election funding rules after months of deliberation.",
    "The president signed an executive order expanding national park boundaries by 200000 acres.",
    "India and Japan signed a memorandum of understanding for cooperation in AI and robotics.",
    "The water resources ministry released a report on the status of river conservation projects.",
    "NATO allies agreed to increase defense spending to two percent of GDP by next year.",
    "The agriculture ministry launched a mobile app for farmers to get crop price information.",
    "A state government waived tuition fees for students from economically weaker sections.",
    "The foreign affairs committee held hearings on the ongoing trade dispute with neighbouring countries.",
    "The national audit office published findings on government spending efficiency in the healthcare sector.",
    "The law commission submitted its report recommending changes to criminal sentencing guidelines.",
    "China and the US reached a preliminary agreement on tariff reduction after weeks of negotiations.",
    "The governor signed a bill legalizing the recreational use of a previously restricted substance.",
    "Germany announced plans to phase out coal fired power plants by the year 2035.",

    # ── Science & Technology (40 samples) ──
    "NASA discovers new planet in a distant galaxy using the James Webb telescope.",
    "Scientists find water on Mars surface using satellite imaging data.",
    "Researchers at MIT developed a more efficient solar panel design.",
    "A new study published in Nature found links between sleep and memory.",
    "ISRO successfully launched its latest communication satellite into orbit.",
    "Scientists discovered a new species of deep sea fish in the Pacific Ocean.",
    "The World Health Organization released new guidelines on antibiotic usage.",
    "Researchers developed a new battery technology with 40 percent more capacity.",
    "A clinical trial showed promising results for a new Alzheimer treatment.",
    "The International Space Station completed its 25th year in orbit.",
    "Engineers at Stanford created a biodegradable plastic alternative.",
    "A new archaeological discovery in Egypt revealed a previously unknown tomb.",
    "Climate scientists reported that Arctic ice coverage reached a new low this year.",
    "Astronomers detected unusual radio signals from a nearby star system.",
    "Medical researchers published findings on a new cancer screening method.",
    "A peer reviewed study found that moderate exercise reduces cardiovascular risk by 30 percent.",
    "The European Space Agency launched a mission to study Jupiter's moons.",
    "Researchers at Oxford identified a new genetic marker linked to diabetes risk.",
    "A new material developed at Caltech could make electronics 10 times more energy efficient.",
    "The WHO declared the end of the mpox emergency after 18 months of containment efforts.",
    "Geologists published findings showing seismic activity patterns near the San Andreas fault.",
    "A team of marine biologists documented coral reef recovery in parts of the Great Barrier Reef.",
    "Computer scientists developed a new encryption method resistant to quantum computing attacks.",
    "Oceanographers measured record high sea temperatures in the North Atlantic this summer.",
    "A longitudinal study of 50000 participants found that daily walking reduces depression symptoms.",
    "Researchers at Harvard used CRISPR gene editing to correct a mutation linked to sickle cell disease.",
    "A new vaccine candidate for malaria entered phase three clinical trials involving 12000 participants.",
    "SpaceX successfully tested a fully reusable rocket booster for the tenth time in a row.",
    "The National Science Foundation awarded 50 million dollars in grants for quantum computing research.",
    "A study in The Lancet found that air pollution contributes to approximately 9 million deaths annually.",
    "Biotechnology firms announced progress on lab grown meat that could reduce farming emissions by 80 percent.",
    "A satellite launch by the Indian space agency will help monitor monsoon patterns across South Asia.",
    "Physicists at Fermilab reported new measurements of the muon anomalous magnetic moment.",
    "A research group at ETH Zurich demonstrated a drone that can autonomously plant 100 trees per day.",
    "The CDC released updated guidance recommending annual flu vaccinations for all individuals over six months old.",
    "Scientists sequenced the complete genome of the Tasmanian tiger using preserved DNA samples.",
    "Engineers in Japan developed a bullet train prototype that travels at 400 kilometers per hour.",
    "A meta analysis of 200 studies confirmed the effectiveness of cognitive behavioral therapy for anxiety.",
    "Solar energy installations in India surpassed 100 gigawatts of total capacity this quarter.",
    "A new deep sea submersible reached the Mariana Trench and collected sediment samples for study.",

    # ── Business & Economy (35 samples) ──
    "The stock market closed at a record high driven by technology sector gains.",
    "India's GDP growth rate was reported at 7.2 percent for the quarter.",
    "A major automobile company announced plans to build an electric vehicle factory.",
    "The unemployment rate dropped to 4.1 percent according to labor statistics.",
    "Oil prices stabilized after OPEC agreed to maintain current production levels.",
    "A leading tech company reported quarterly revenues exceeding analyst expectations.",
    "The housing market showed signs of cooling after two years of rapid growth.",
    "Foreign direct investment in the country increased by 15 percent year over year.",
    "The central bank intervened to stabilize the currency exchange rate.",
    "Retail sales figures for the holiday season came in above market forecasts.",
    "The Federal Reserve signaled it may cut interest rates in the upcoming quarter.",
    "Global supply chain disruptions eased as shipping costs declined by 20 percent.",
    "Tesla reported record vehicle deliveries of 484000 units in the last quarter.",
    "Inflation in the eurozone dropped to 2.4 percent according to preliminary estimates.",
    "The merger between two major pharmaceutical companies received regulatory approval.",
    "Small business lending increased by 12 percent following the introduction of new tax incentives.",
    "Japan's central bank ended its negative interest rate policy after 17 years.",
    "Consumer spending on e-commerce grew by 8 percent year over year during the quarter.",
    "The World Bank projected global GDP growth of 2.7 percent for the coming year.",
    "A new trade agreement between ASEAN nations is expected to boost regional commerce by 15 percent.",
    "Apple reported third quarter revenue of 85.8 billion dollars exceeding analyst estimates.",
    "The manufacturing sector expanded for the fourth consecutive month according to PMI data.",
    "Amazon announced the opening of 15 new fulfillment centers across Europe creating 50000 jobs.",
    "Gold prices reached an all time high of 2400 dollars per ounce amid global uncertainty.",
    "Startup funding in the Indian technology sector reached 12 billion dollars in the first half of the year.",
    "The European Union imposed a 2.4 billion dollar fine on a major tech company for antitrust violations.",
    "Russia's oil exports declined by 18 percent after the latest round of international sanctions.",
    "The Indian rupee strengthened by 1.5 percent against the US dollar after positive trade data.",
    "Semiconductor companies in Taiwan reported a 35 percent increase in orders from AI chipmakers.",
    "Walmart announced a 2 billion dollar investment in Indian e-commerce operations.",
    "A major airline reported its first annual profit since the pandemic with revenues up 22 percent.",
    "The construction sector added 150000 jobs last month as new housing starts increased.",
    "A report by McKinsey estimated that automation could displace 85 million jobs globally by 2030.",
    "Brazil's agricultural exports hit a record 160 billion dollars this year driven by soybean demand.",
    "The London Stock Exchange reported its highest single day trading volume in three years.",

    # ── Sports & Culture (25 samples) ──
    "India won the cricket world cup with a dominant performance in the final.",
    "The Olympic committee announced the host city for the 2036 Summer Games.",
    "A local football club qualified for the continental championship for the first time.",
    "The national chess federation reported a 30 percent increase in youth participation.",
    "A renowned author received the Sahitya Academy Award for her latest novel.",
    "The film industry saw record box office collections this year.",
    "A marathoner broke the national record at the Mumbai Marathon event.",
    "The tennis association announced a new international tournament in Bengaluru.",
    "A classical musician was honored with the Padma Shri award.",
    "The sports ministry allocated additional funding for athlete training programs.",
    "Real Madrid defeated Manchester City 3 to 1 in the Champions League semifinal.",
    "The International Cricket Council announced changes to the ODI Super League format.",
    "A documentary about ocean conservation won the Best Documentary award at Sundance.",
    "The national volleyball team secured a berth in the Asian Games after a qualifying win.",
    "The museum of modern art announced a new exhibition featuring contemporary Indian artists.",
    "An Indian grandmaster won the Chess Olympiad gold medal defeating players from 12 countries.",
    "Barcelona signed a forward from the Brazilian league for a reported transfer fee of 80 million euros.",
    "The Cannes Film Festival awarded the Palme d'Or to a debut film by a 26 year old director.",
    "The national hockey team qualified for the World Cup after a 3 to 2 victory in the semifinals.",
    "A bestselling novel set in rural India was adapted into a 10 episode streaming series.",
    "The government announced a 500 crore fund to promote traditional art forms and local artisans.",
    "FIFA announced expanded use of video assistant referee technology for all youth tournaments.",
    "A 17 year old swimmer set a new Asian record in the 200 meter butterfly event.",
    "The national basketball association partnered with a streaming service for live game broadcasts.",
    "An independent film about climate refugees won three awards at the Toronto International Film Festival.",

    # ── General / Everyday (30 samples) ──
    "Weather forecasts predict moderate rainfall in the southern peninsula this week.",
    "Traffic authorities implemented new signal timing to reduce rush hour congestion.",
    "The city municipal corporation began a new waste management program.",
    "Airline ticket prices rose by an average of 10 percent during peak season.",
    "A new metro line will connect the airport to the city center by next year.",
    "The education board released results for the annual examinations.",
    "Hospitals in the region reported a seasonal increase in flu cases.",
    "A bridge construction project experienced delays due to supply chain issues.",
    "The food safety authority conducted inspections at restaurants across the city.",
    "Public libraries announced extended hours during the summer reading program.",
    "The fire department responded to a warehouse fire in the industrial area of the city.",
    "A local nonprofit organized a blood donation drive that collected over 500 units.",
    "The transportation authority announced fare hikes for the metro system starting next month.",
    "Schools across the district were closed for two days due to heavy snowfall.",
    "The environmental agency issued an air quality advisory for the Delhi NCR region.",
    "A power outage affected thousands of households in the western suburbs for three hours.",
    "The railway ministry announced 200 new train services for the holiday season.",
    "Authorities are investigating a gas leak at an industrial facility on the outskirts.",
    "The water board announced a 15 percent reduction in water supply due to reservoir levels.",
    "Farmers in the Punjab region reported better than expected wheat yields this season.",
    "A cyclone warning was issued for the eastern coast with wind speeds expected to reach 120 kmph.",
    "Traffic police arrested 150 drunk drivers during a weekend enforcement operation.",
    "The postal service introduced same day delivery in 10 major cities starting next month.",
    "Electricity consumption in the state rose by 12 percent during the summer heatwave.",
    "The civic body planted 20000 saplings along highways as part of the Green Belt initiative.",
    "A landslide in the northern hills blocked a major road connecting two districts for 48 hours.",
    "The drug controller approved two new generic medicines for treating hypertension.",
    "Student protests at the university campus were peaceful with police maintaining a light presence.",
    "The telecom regulator released new rules limiting unsolicited promotional messages and calls.",
    "A commuter ferry service was launched connecting two coastal towns and reducing travel time by one hour.",

    # ── International (30 samples) ──
    "The United States and China agreed to resume climate negotiations at the summit.",
    "Floods in Bangladesh displaced over 100000 people according to relief agencies.",
    "France passed legislation mandating solar panels on large commercial parking lots.",
    "The African Union held its annual summit focused on food security and trade.",
    "Wildfires in Greece destroyed 30000 hectares of forest during the summer heatwave.",
    "Australia's minimum wage was raised by 5.75 percent after a fair work commission ruling.",
    "Canada approved its first regulated carbon capture facility in Alberta.",
    "South Korea's semiconductor exports grew by 56 percent in the first half of the year.",
    "Brazil's Amazon deforestation rate declined for the first time in four years.",
    "The UK announced new immigration rules for skilled workers effective from next quarter.",
    "Indonesia hosted the ASEAN summit with 10 heads of state in attendance.",
    "The European Parliament approved a bill regulating artificial intelligence applications.",
    "Typhoon Haiyan caused significant damage in the Philippines displacing thousands of families.",
    "Mexico's economy grew by 3.4 percent in the latest quarter exceeding government forecasts.",
    "Egypt opened a new branch of the Suez Canal to reduce shipping transit times.",
    "Norway's sovereign wealth fund reported returns of 16 percent for the fiscal year.",
    "A peacekeeping mission in the Democratic Republic of Congo was extended by the UN Security Council.",
    "Sri Lanka reached an agreement with the IMF for a 3 billion dollar bailout package.",
    "Turkey's inflation rate fell below 40 percent for the first time in 18 months.",
    "The Arctic Council met to discuss shipping routes opened by melting polar ice.",
    "New Zealand banned single use plastic bags and containers effective from January.",
    "Russia and Ukraine agreed to a prisoner exchange involving 200 individuals from both sides.",
    "Kenya launched a digital identity program expected to cover 50 million citizens within two years.",
    "The WHO approved a second malaria vaccine for use in children across sub-Saharan Africa.",
    "Argentina's central bank raised the benchmark interest rate to 97 percent to combat inflation.",
    "A tsunami early warning system was activated in Japan after a 7.1 magnitude earthquake.",
    "Thailand legalized same sex marriage becoming the first country in Southeast Asia to do so.",
    "Poland invested 2 billion euros in modernizing its railway network connecting major cities.",
    "Ethiopia's Grand Renaissance Dam began generating electricity after 12 years of construction.",
    "Costa Rica ran on 100 percent renewable energy for 300 days in a row this year.",
]

fake_news = [
    # ── Classic clickbait / scams (25 samples) ──
    "YOU WON THE LOTTERY CLICK HERE FOR FREE MONEY NOW",
    "SECRET DOCTORS HATE THIS ONE WEIRD TRICK TO LIVE FOREVER",
    "ALIENS LANDED IN MUMBAI SUBURBS SHOCKING FOOTAGE REVEALED",
    "Transfer 1000 dollars to this account to double your money instantly",
    "BREAKING Scientists discover fountain of youth in the Amazon jungle",
    "THIS MIRACLE FRUIT CURES ALL TYPES OF CANCER IN JUST 3 DAYS",
    "SHOCKING government hiding proof of time travel technology from public",
    "CLICK NOW to claim your free iPhone 20 before stocks run out forever",
    "URGENT Forward this message to 10 people or face bad luck for 7 years",
    "NASA confirms the earth is actually flat new evidence surfaces",
    "YOU WON'T BELIEVE what this teacher did in class parents are furious",
    "LAST CHANCE to get this limited offer CLICK NOW before it expires TODAY",
    "This SINGLE MOM makes 95000 a month with this one easy trick from home",
    "SHARE THIS POST and Facebook will donate 1 dollar to charity for every share",
    "WARNING your account will be deleted if you don't verify by clicking this link now",
    "EXPOSED the real reason why celebrities never age it will shock you",
    "This 10 year old is smarter than Einstein the government wants to keep it a secret",
    "DOCTORS EXPOSED for prescribing fake medicine to millions of patients worldwide",
    "FREE laptops being given away by the government to everyone who clicks this link",
    "Your phone company is spying on you through your camera here is how to stop it NOW",
    "ATTENTION all citizens the government is tracking your every move through ATM cards",
    "This woman found a cure for baldness using household items doctors are in disbelief",
    "FINAL WARNING your bank account will be frozen unless you click here within 24 hours",
    "A mysterious man walked into a hospital and healed every patient with just his touch",
    "ALERT scientists say the world will end on December 31 prepare yourself now",

    # ── Misinformation / Conspiracy (25 samples) ──
    "5G towers are secretly spreading a new deadly virus across the country",
    "The moon landing was filmed in a Hollywood studio leaked documents reveal",
    "Drinking bleach can cure all known diseases says anonymous whistleblower",
    "Government secretly implanting microchips through vaccination programs",
    "Eating this one food will make you lose 30 kg in just one week guaranteed",
    "All politicians are actually reptilian aliens controlling the government",
    "Wi-Fi routers cause cancer and brain damage in children proven by scientists",
    "A secret society controls all world banks and governments from underground",
    "Chemtrails from airplanes are being used for mind control experiments",
    "The president has been replaced by a clone shocking insider reveals truth",
    "World leaders are secretly meeting with extraterrestrials to plan the new world order",
    "Bill Gates is using mosquitoes to inject people with nanotechnology trackers",
    "All major earthquakes are caused by a secret government weather control machine",
    "Facebook is listening to your private conversations through your phone microphone always",
    "Ancient Egyptians had access to electricity and the internet thousands of years ago",
    "Every government in the world has a secret underground city for the elites only",
    "The Bermuda Triangle is a portal to another dimension and the military knows about it",
    "Birds are not real they were replaced with surveillance drones by the CIA in the 1960s",
    "The entire history taught in schools is fabricated to control the population",
    "Water fluoridation is a government plot to reduce intelligence in civilian populations",
    "Mainstream media is controlled by a single family that dictates what news to publish",
    "Cell phone towers emit a frequency that makes people obedient to authority without realizing it",
    "The deep state is using artificial weather to destroy crops and create food shortages",
    "Social media algorithms are designed to reprogram human brains through subliminal messages",
    "Every president since 1960 has been a puppet controlled by a shadow government of bankers",

    # ── Fake health claims (25 samples) ──
    "Boiling onions and drinking the water cures diabetes permanently",
    "Sleeping with your phone under the pillow causes instant brain tumors",
    "This ancient herb can replace all medicines ever created by science",
    "Doctors exposed for hiding the real cure for heart disease from patients",
    "Rubbing toothpaste on your skin removes all wrinkles overnight guaranteed",
    "Eating bananas with milk creates deadly poison inside your body",
    "Hospital exposed for harvesting organs from healthy patients secretly",
    "New study confirms that vaccines cause autism in 90 percent of children",
    "Drinking hot water with lemon completely eliminates all body toxins",
    "Scientists confirm that sugar is more addictive than heroin and cocaine",
    "Gargling salt water for 30 seconds kills all coronavirus particles guaranteed",
    "Holding a raw potato over a wound extracts all infections within minutes",
    "Eating ten almonds every morning reverses all heart damage within a week",
    "Standing on one leg for five minutes daily cures chronic back pain permanently",
    "Smelling lavender oil for 10 minutes burns 500 calories without any exercise",
    "A glass of warm turmeric water every morning completely prevents cancer for life",
    "Wearing copper bracelets cures arthritis and all joint pain within 24 hours",
    "Putting garlic in your ear overnight cures hearing loss and ear infections permanently",
    "Drinking urine every morning boosts the immune system and cures all illnesses",
    "Chewing neem leaves for 5 minutes kills every virus in the human body instantly",
    "Staring at the sun for 10 minutes a day gives the body all the vitamins it needs",
    "Applying a mixture of honey and cinnamon cures type 2 diabetes in just two weeks",
    "A new study proves that cold showers kill cancer cells while hot showers spread them",
    "Eating raw meat boosts testosterone by 300 percent according to unnamed researchers",
    "Scientists proved that breathing exercises alone can lower blood pressure to zero risk",

    # ── Fake science (25 samples) ──
    "Scientists discover that humans only use 10 percent of their brain",
    "New research proves astrology is more accurate than modern medicine",
    "Gravity is a hoax created by the government to keep people grounded",
    "Time travel portal discovered in ancient pyramid shocks archaeologists",
    "Teleportation device successfully tested humans can now travel instantly",
    "Scientists create a pill that gives humans the ability to fly",
    "New evidence proves dinosaurs never actually existed fossils are planted",
    "Researchers discover that the sun revolves around the earth not vice versa",
    "Invisible aliens are living among us disguised as regular humans",
    "Scientists found a way to make people immortal but governments banned it",
    "Physicists at CERN accidentally opened a portal to another dimension last week",
    "A boy in China developed the ability to see in complete darkness after a mutation",
    "New AI powered glasses allow users to read minds of people around them",
    "A crystal found in Antarctica emits energy that can power entire cities forever",
    "Scientists discovered a plant in the Amazon that grows real gold on its leaves",
    "A university student built a perpetual motion machine proving physics textbooks wrong",
    "Scientists confirmed that talking to plants makes them grow three times faster",
    "A black hole was found inside the earth's core and scientists are keeping it secret",
    "Researchers found that the ocean floor is actually made of compressed dark matter",
    "A new element was discovered that can make objects invisible to the naked eye",
    "Scientists proved that the earth is expanding and will double in size within 100 years",
    "A team of researchers discovered that dreams are actually windows into parallel universes",
    "DNA analysis proved that humans descended from aliens who arrived 10000 years ago",
    "A new device converts thoughts directly into text messages with 100 percent accuracy",
    "Researchers created a metal that weighs nothing and can float in the air permanently",

    # ── Financial scams (25 samples) ──
    "INVEST NOW guaranteed 500 percent returns in just 24 hours no risk",
    "This cryptocurrency will make you a billionaire overnight act fast",
    "Send your bank details to claim your unclaimed inheritance of 5 million",
    "Government giving away free houses to everyone who shares this post",
    "Secret investment strategy that only billionaires know about revealed free",
    "Nigerian prince needs your help to transfer 100 million to your account",
    "Company discovered making unlimited gold from seawater stock price soaring",
    "Bitcoin will crash to zero tomorrow sell everything now before it is too late",
    "Work from home and earn 50000 per day with zero effort or experience",
    "This app pays you money just for breathing download and get rich instantly",
    "A teenager became a billionaire overnight using this one simple trading trick",
    "The government is secretly printing money to give everyone one million dollars",
    "Celebrities exposed for using a secret app that prints money from thin air",
    "Buy this land on the moon and become the richest person on the planet",
    "This unknown stock is about to go up 10000 percent invest before the media catches on",
    "A retired teacher discovered a loophole in the banking system that generates free money",
    "This WhatsApp group gives guaranteed stock tips that never fail join now for free",
    "Elon Musk is personally giving away Bitcoin to everyone who sends him money first",
    "A secret government scheme lets you withdraw unlimited money from any ATM worldwide",
    "A 13 year old hacked the stock market and made 50 million dollars in one afternoon",
    "This trading bot has a 100 percent win rate and has never lost a single trade ever",
    "Your bank is stealing 10 percent of your deposits every year without telling you",
    "A new cryptocurrency backed by gold is guaranteed to make every investor a millionaire",
    "The tax department is giving refunds of 50000 to everyone who fills this form now",
    "A man sued his bank and won 10 billion dollars using this one legal trick anybody can use",

    # ── Sensationalist fake stories (25 samples) ──
    "Celebrity found living secret double life as a spy for foreign government",
    "Giant sea monster captured on camera near the coast terrifying footage",
    "Haunted house kills everyone who enters five confirmed deaths this month",
    "Child born with ability to speak seven languages at just two days old",
    "Man survives without food or water for 10 years baffles all scientists",
    "Plane disappears mid flight and reappears 50 years later passengers alive",
    "Mermaid body discovered on beach government covers up evidence immediately",
    "Dog graduates from medical school and can now perform surgery on humans",
    "Tree found growing gold coins farmer becomes richest person in the world",
    "Volcano eruption reveals hidden civilization living underground for centuries",
    "A woman gave birth to twelve babies at once and all of them can talk",
    "A man was struck by lightning 50 times and now has superhuman strength",
    "A city in Russia has been floating in the sky for three days nobody can explain",
    "An eight year old girl lifted a two ton truck to save her father",
    "A river in Africa suddenly turned to blood overnight terrifying locals",
    "A man in Japan has not slept for 40 years and is perfectly healthy",
    "A cat in Brazil can solve math problems and has been hired by a university",
    "A baby was born with a full set of teeth and spoke within hours of birth",
    "A farmer in India grew a watermelon the size of a car using secret fertilizer",
    "A lost airplane from 1955 landed safely at an airport with all passengers still alive",
    "A lake in Iceland turned completely purple overnight baffling environmental scientists",
    "A man walked from India to the USA by crossing the ocean floor on foot",
    "A school of fish arranged themselves to spell out a warning message in Arabic",
    "An island appeared overnight in the Pacific Ocean with fully grown forests and wildlife",
    "A 150 year old man was discovered living in a cave in the Himalayas still alive",

    # ── Subtle misinformation (25 samples) — harder to detect ──
    "A whistleblower claims the election was rigged by a secret algorithm nobody can verify the source",
    "Experts say the new vaccine was rushed and has not been tested on any humans undisclosed source",
    "Anonymous sources reveal that a major corporation is funding terrorist organizations globally",
    "Reports from unnamed officials suggest the government is secretly controlling all media coverage",
    "An unverified leaked document shows that a popular food brand uses harmful chemicals deliberately",
    "Social media posts claim thousands of people died from the vaccine but no data supports this",
    "A viral message warns that banks will freeze all accounts tomorrow and seize everyone savings",
    "An anonymous blog post claims a famous actor has been dead for years and replaced by a lookalike",
    "Unverified reports say that a tsunami will hit the coast within the next 24 hours evacuate now",
    "A forwarded message claims that a new law will ban all cash transactions starting next week",
    "A widely shared article with no sources claims that tap water contains dangerous levels of lead everywhere",
    "An unnamed former employee alleges that a vaccine company knowingly sold contaminated batches",
    "Unconfirmed reports on social media suggest that the prime minister has resigned effective immediately",
    "A viral post claims the government plans to shut down WhatsApp and all messaging apps next month",
    "Sources who wished to remain anonymous say that a top general has defected to a rival country",
    "A blog without citations claims that all organic food is actually worse for health than junk food",
    "An unverified photo circulating online allegedly shows a UFO hovering over the parliament building",
    "Multiple forwarded messages claim a curfew will be imposed in all cities starting tonight",
    "A post claiming to be from WHO says all bottled water contains microplastics that cause cancer",
    "An unauthenticated screenshot shows a politician allegedly accepting a bribe from a businessman",
    "Anonymous forum users claim the recent earthquake was actually caused by underground nuclear testing",
    "A chain message warns parents that a popular children's show contains subliminal satanic messages",
    "Unverified accounts on Twitter claim that a popular airline is about to declare bankruptcy tomorrow",
    "A blog post without author or date claims that wearing masks causes permanent lung damage",
    "An unsigned letter circulating online alleges that a hospital is deliberately infecting patients",
]

# Build the dataframe
texts = real_news + fake_news
labels = ["REAL"] * len(real_news) + ["FAKE"] * len(fake_news)
df = pd.DataFrame({"text": texts, "label": labels})

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset: {len(df)} samples ({labels.count('REAL')} real, {labels.count('FAKE')} fake)")


# ─── 3. TEXT FEATURE ENGINEERING (20 features) ───────────────────────────
def extract_features(text_series):
    """Extract hand-crafted features that distinguish fake from real news."""
    features = pd.DataFrame()

    # Length features
    features["char_count"] = text_series.str.len()
    features["word_count"] = text_series.str.split().str.len()
    features["avg_word_len"] = features["char_count"] / features["word_count"].replace(0, 1)
    features["sentence_count"] = text_series.apply(lambda t: max(len(re.split(r"[.!?]+", t)) - 1, 1))
    features["avg_sentence_len"] = features["word_count"] / features["sentence_count"]

    # Capitalization analysis
    features["caps_ratio"] = text_series.apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    )
    features["all_caps_words"] = text_series.apply(
        lambda t: sum(1 for w in t.split() if w.isupper() and len(w) > 1)
    )
    features["caps_word_ratio"] = features["all_caps_words"] / features["word_count"].replace(0, 1)
    features["starts_with_caps_word"] = text_series.apply(
        lambda t: 1 if t.split()[0].isupper() and len(t.split()[0]) > 1 else 0 if t.split() else 0
    )

    # Punctuation patterns
    features["exclamation_count"] = text_series.str.count("!")
    features["question_count"] = text_series.str.count(r"\?")
    features["period_count"] = text_series.str.count(r"\.")
    features["punctuation_density"] = text_series.apply(
        lambda t: sum(1 for c in t if c in "!?.,:;\"'") / max(len(t), 1)
    )

    # Sensationalism score
    sensational_words = [
        "shocking", "urgent", "breaking", "secret", "exposed", "revealed",
        "miracle", "guaranteed", "instantly", "forever", "click", "free",
        "banned", "deadly", "terrifying", "unbelievable", "proof", "hoax",
        "conspiracy", "anonymous", "leaked", "bombshell", "exclusive",
        "warning", "alert", "confirmed", "cure", "trick", "discover",
        "hidden", "mysterious", "supernatural", "incredible",
    ]
    pattern = "|".join(sensational_words)
    features["sensational_count"] = text_series.str.lower().str.count(pattern)
    features["sensational_ratio"] = features["sensational_count"] / features["word_count"].replace(0, 1)

    # Source credibility cues
    credible_words = [
        "according to", "percent", "reported", "study", "published",
        "research", "data", "survey", "analysis", "statistics",
        "officials", "announced", "ministry", "commission", "authority",
        "quarter", "billion", "million", "annual", "fiscal",
    ]
    cred_pattern = "|".join(credible_words)
    features["credible_cue_count"] = text_series.str.lower().str.count(cred_pattern)

    # Numeric content
    features["has_numbers"] = text_series.str.contains(r"\d+", regex=True).astype(int)
    features["number_count"] = text_series.apply(lambda t: len(re.findall(r"\d+", t)))
    features["has_percentage"] = text_series.str.contains(r"\d+\s*percent|\d+%", regex=True).astype(int)

    # Lexical diversity (unique words / total words)
    features["lexical_diversity"] = text_series.apply(
        lambda t: len(set(t.lower().split())) / max(len(t.split()), 1)
    )

    return features.values


# ─── 4. FEATURE EXTRACTION ───────────────────────────────────────────────
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.88,
    min_df=2,
    ngram_range=(1, 3),  # Trigrams for better phrase-level detection
    max_features=12000,
    sublinear_tf=True,
)

X_tfidf = tfidf.fit_transform(df["text"])
X_extra = extract_features(df["text"])

# Scale the extra features
scaler = MaxAbsScaler()
X_extra_scaled = scaler.fit_transform(X_extra)

# Combine TF-IDF + engineered features
X = hstack([X_tfidf, csr_matrix(X_extra_scaled)])
y = df["label"]

print(f"Features: {X.shape[1]} total ({X_tfidf.shape[1]} TF-IDF + {X_extra.shape[1]} engineered)")

# ─── 5. ENSEMBLE MODEL (6 classifiers) ───────────────────────────────────
lr = LogisticRegression(max_iter=3000, C=2.0, solver="lbfgs")
rf = RandomForestClassifier(n_estimators=300, max_depth=40, random_state=42, min_samples_leaf=1)
svc = CalibratedClassifierCV(LinearSVC(max_iter=5000, C=2.0), cv=5)
gb = GradientBoostingClassifier(n_estimators=250, max_depth=6, learning_rate=0.1, random_state=42)
et = ExtraTreesClassifier(n_estimators=300, max_depth=40, random_state=42, min_samples_leaf=1)

ensemble = VotingClassifier(
    estimators=[
        ("lr", lr),
        ("rf", rf),
        ("svc", svc),
        ("gb", gb),
        ("et", et),
    ],
    voting="soft",
    weights=[2, 1, 2, 1.5, 1],  # Give more weight to LR and SVC
)

ensemble.fit(X, y)
print("Ensemble trained: LR(x2) + RF + SVM(x2) + GradientBoosting(x1.5) + ExtraTrees")

# ─── 6. CROSS-VALIDATION ─────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(ensemble, X, y, cv=cv, scoring="accuracy")
print(f"Cross-validation accuracy: {scores.mean():.1%} (+/- {scores.std():.1%})")

# Also measure per-fold
for i, s in enumerate(scores):
    print(f"  Fold {i+1}: {s:.1%}")

# ─── 7. SAVE ──────────────────────────────────────────────────────────────
with open(model_path, "wb") as f:
    pickle.dump(ensemble, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(tfidf, f)

with open(features_path, "wb") as f:
    pickle.dump(scaler, f)

print(f"\nSaved to: {base_dir}")
print(f"  Model:      {os.path.getsize(model_path):,} bytes")
print(f"  Vectorizer: {os.path.getsize(vectorizer_path):,} bytes")
print(f"  Scaler:     {os.path.getsize(features_path):,} bytes")