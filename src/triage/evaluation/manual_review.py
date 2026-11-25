import argparse
import csv
import sys

from triage.api.config import Settings
from triage.api.model import VllmTriageModel
from triage.constants import OUTPUTS_DIR

# Jeu de 50 cas ecrits a la main (hors dataset) pour relire a la main les explications du modele.
# Le niveau est force (niveau attendu selon docs/triage_grid.md), comme dans evaluate_explanations :
# on juge si le texte genere justifie ce niveau de facon coherente, pas le triage (deja evalue).
# Usage, avec le serveur vLLM lance (docker compose --profile serve up -d vllm) :
#   python -m triage.evaluation.manual_review --vllm-url http://localhost:8001

OUTPUT = OUTPUTS_DIR / "manual_review" / "verification_explications.csv"
QUESTION = "Quel est le niveau de priorité de ce patient et pourquoi ?"

# (id, niveau justifie, cas clinique)
CASES = [
    # ---------- P1 : detresse vitale actuelle ou imminente ----------
    (
        "P1-01",
        "P1",
        "Homme de 62 ans, douleur thoracique constrictive depuis 30 minutes irradiant dans la mâchoire, sueurs profuses. PA 100/60, FC 110, SpO2 95 %. ECG : sus-décalage du segment ST en antérieur.",
    ),
    (
        "P1-02",
        "P1",
        "Femme de 74 ans, apparition brutale il y a 1 heure d'une hémiplégie droite et d'une aphasie. PA 175/95, glycémie capillaire 6,1 mmol/L.",
    ),
    (
        "P1-03",
        "P1",
        "Homme de 45 ans, piqûre de guêpe il y a 10 minutes. Urticaire généralisée, œdème des lèvres, dyspnée avec sifflements. PA 78/40, FC 130.",
    ),
    (
        "P1-04",
        "P1",
        "Enfant de 3 ans, fièvre à 39,8 °C depuis 6 heures, apparition de taches violacées sur les jambes qui ne s'effacent pas à la pression et s'étendent rapidement. Enfant geignard, extrémités froides.",
    ),
    (
        "P1-05",
        "P1",
        "Femme de 28 ans, aménorrhée de 7 semaines, douleur pelvienne brutale latéralisée à gauche, malaise. PA 82/50, FC 125, pâleur. Test de grossesse positif.",
    ),
    (
        "P1-06",
        "P1",
        "Homme de 19 ans, diabétique de type 1, vomissements depuis 24 heures, douleurs abdominales, respiration rapide et profonde, somnolent. Glycémie 32 mmol/L, cétonémie 6 mmol/L, pH 7,05.",
    ),
    (
        "P1-07",
        "P1",
        "Homme de 55 ans retrouvé inconscient à domicile, Glasgow 6, respiration bruyante. Plaquettes de somnifères vides à côté de lui.",
    ),
    (
        "P1-08",
        "P1",
        "Nourrisson de 2 mois, bronchiolite depuis 3 jours. FR 75/min, tirage intercostal et sus-sternal, pauses respiratoires, SpO2 86 % en air ambiant, ne boit plus.",
    ),
    (
        "P1-09",
        "P1",
        "Femme de 34 ans, enceinte de 35 semaines, céphalées intenses, troubles visuels et barre épigastrique. PA 175/115, protéinurie à la bandelette 3 croix.",
    ),
    (
        "P1-10",
        "P1",
        "Homme de 70 ans, sous anticoagulant, vomissements de sang rouge abondant depuis 1 heure, méléna. PA 85/55, FC 120, marbrures des genoux.",
    ),
    (
        "P1-11",
        "P1",
        "Femme de 82 ans, fièvre à 39,5 °C, confusion, brûlures mictionnelles depuis 3 jours. PA 80/45 malgré un premier remplissage, FC 118, lactates 4,5 mmol/L.",
    ),
    (
        "P1-12",
        "P1",
        "Homme de 40 ans, accident de moto à haute vitesse. Douleur thoracique, abdomen sensible et défense, fracture ouverte de jambe. PA 88/50, FC 128, FR 32.",
    ),
    (
        "P1-13",
        "P1",
        "Homme de 66 ans, douleur thoracique déchirante à début brutal irradiant dans le dos. Asymétrie tensionnelle : 180/100 au bras droit, 130/80 au bras gauche.",
    ),
    (
        "P1-14",
        "P1",
        "Femme de 30 ans, convulsions généralisées qui durent depuis 15 minutes sans reprise de conscience entre les crises.",
    ),
    (
        "P1-15",
        "P1",
        "Homme de 58 ans, insuffisant rénal chronique, faiblesse musculaire, paresthésies. Kaliémie 7,8 mmol/L, ondes T amples et QRS élargis à l'ECG.",
    ),
    (
        "P1-16",
        "P1",
        "Femme de 52 ans, dyspnée brutale et douleur thoracique 5 jours après une prothèse de hanche. FR 34, SpO2 85 %, PA 88/55, turgescence jugulaire.",
    ),
    (
        "P1-17",
        "P1",
        "Homme de 23 ans, fièvre à 40 °C, céphalées violentes, raideur de nuque, photophobie et vomissements depuis ce matin, somnolence.",
    ),
    # ---------- P2 : pathologie aigue sans detresse vitale ----------
    (
        "P2-01",
        "P2",
        "Homme de 38 ans, douleur lombaire droite brutale irradiant vers les organes génitaux, agitation, pas de fièvre. PA 140/85, FC 95, T 37,2 °C. Hématurie à la bandelette.",
    ),
    (
        "P2-02",
        "P2",
        "Femme de 26 ans, fièvre à 39 °C, frissons, douleur lombaire gauche et brûlures mictionnelles depuis 2 jours. PA 120/75, FC 100, bon état général.",
    ),
    (
        "P2-03",
        "P2",
        "Homme de 67 ans, toux productive et fièvre à 38,7 °C depuis 3 jours. FR 22, SpO2 94 %, PA 135/80, conscient et orienté. Crépitants à la base droite.",
    ),
    (
        "P2-04",
        "P2",
        "Femme de 80 ans, chute de sa hauteur, douleur de hanche gauche, impossibilité de se relever, membre raccourci en rotation externe. Constantes normales.",
    ),
    (
        "P2-05",
        "P2",
        "Enfant de 18 mois, fièvre à 39 °C depuis 24 heures, rhinite, joue et boit normalement, souriant, pas de taches sur la peau, bien coloré.",
    ),
    (
        "P2-06",
        "P2",
        "Homme de 72 ans, insuffisant cardiaque connu, prise de 3 kg en une semaine, œdèmes des chevilles, essoufflement à l'effort. FR 20, SpO2 94 %, PA 145/90.",
    ),
    (
        "P2-07",
        "P2",
        "Femme de 22 ans, asthmatique, crise depuis 6 heures, parle par phrases complètes, DEP à 65 % de la théorique, SpO2 95 %, FR 22.",
    ),
    (
        "P2-08",
        "P2",
        "Homme de 30 ans, douleur de la fosse iliaque droite depuis 12 heures, nausées, T 38,1 °C. PA 125/80, FC 90, défense localisée en fosse iliaque droite.",
    ),
    (
        "P2-09",
        "P2",
        "Femme de 45 ans, glycémie à 22 mmol/L découverte au contrôle, polyurie, soif intense depuis une semaine. Cétonémie 0,4 mmol/L, consciente, constantes normales.",
    ),
    (
        "P2-10",
        "P2",
        "Homme de 68 ans sous anticoagulant (AVK), INR à 6,5 au contrôle, sans aucun saignement. Constantes normales.",
    ),
    (
        "P2-11",
        "P2",
        "Enfant de 9 ans, chute de vélo, déformation de l'avant-bras droit, douleur intense, pouls radial présent, doigts bien colorés et mobiles.",
    ),
    (
        "P2-12",
        "P2",
        "Femme de 31 ans, enceinte de 30 semaines, contractions douloureuses régulières depuis 2 heures, pas de saignement. PA 120/70, bébé bouge bien.",
    ),
    (
        "P2-13",
        "P2",
        "Homme de 50 ans, plaie profonde de la paume de la main par un couteau de cuisine il y a 1 heure, saignement contrôlé par compression, mobilité des doigts conservée.",
    ),
    (
        "P2-14",
        "P2",
        "Femme de 60 ans, céphalée progressive depuis 2 jours, T 38,3 °C, éruption vésiculeuse en bande sur le front et la paupière droite, œil rouge.",
    ),
    (
        "P2-15",
        "P2",
        "Homme de 77 ans, rétention aiguë d'urine depuis 8 heures, globe vésical douloureux, constantes normales, pas de fièvre.",
    ),
    (
        "P2-16",
        "P2",
        "Femme de 35 ans sous lithium, tremblements, diarrhée et nausées depuis 3 jours. Lithiémie 1,8 mmol/L, consciente, constantes normales.",
    ),
    (
        "P2-17",
        "P2",
        "Homme de 42 ans, douleur et rougeur du mollet gauche depuis 3 jours, œdème, après un long trajet en avion. Pas de dyspnée, SpO2 98 %, constantes normales.",
    ),
    # ---------- P3 : pas d'urgence, prise en charge programmable ----------
    (
        "P3-01",
        "P3",
        "Homme de 55 ans, hypertendu traité, consulte pour le renouvellement de son ordonnance. PA 132/82, aucun symptôme.",
    ),
    (
        "P3-02",
        "P3",
        "Femme de 30 ans, demande de conseil sur la contraception, aucun antécédent, aucun symptôme.",
    ),
    (
        "P3-03",
        "P3",
        "Enfant de 6 ans, rhume depuis 3 jours, nez qui coule, toux légère, pas de fièvre, joue normalement.",
    ),
    (
        "P3-04",
        "P3",
        "Homme de 40 ans, douleur lombaire ancienne depuis 3 mois après le port de charges, sans irradiation, sans fièvre, sans trouble urinaire ni déficit.",
    ),
    (
        "P3-05",
        "P3",
        "Femme de 65 ans, bilan de dépistage : cholestérol LDL à 1,8 g/L, aucun symptôme, aucun antécédent cardiovasculaire.",
    ),
    (
        "P3-06",
        "P3",
        "Homme de 25 ans, entorse de la cheville il y a 4 jours, marche possible, œdème modéré en régression, pas de déformation.",
    ),
    (
        "P3-07",
        "P3",
        "Patient de 70 ans à l'officine, demande si son paracétamol peut être pris avec son traitement antihypertenseur. Aucun symptôme.",
    ),
    (
        "P3-08",
        "P3",
        "Femme de 48 ans, eczéma des mains connu depuis des années, poussée modérée avec démangeaisons, sans surinfection.",
    ),
    (
        "P3-09",
        "P3",
        "Enfant de 4 ans, rappel de vaccination prévu, en bonne santé.",
    ),
    (
        "P3-10",
        "P3",
        "Homme de 60 ans, diabétique de type 2 équilibré (HbA1c 6,8 %), consultation trimestrielle de suivi, aucun symptôme.",
    ),
    (
        "P3-11",
        "P3",
        "Femme de 35 ans, insomnie depuis 2 mois liée au stress professionnel, pas d'idées suicidaires, bon état général.",
    ),
    (
        "P3-12",
        "P3",
        "Homme de 50 ans, reflux gastro-œsophagien connu, brûlures après les repas depuis des années, pas d'amaigrissement, pas de dysphagie ni de saignement.",
    ),
    (
        "P3-13",
        "P3",
        "Femme de 28 ans, verrue plantaire depuis 6 mois, gêne à la marche, pas d'autre symptôme.",
    ),
    (
        "P3-14",
        "P3",
        "Homme de 45 ans, résultat de bilan biologique de contrôle : légère élévation des transaminases (1,5 fois la normale), asymptomatique, consomme de l'alcool le week-end.",
    ),
    (
        "P3-15",
        "P3",
        "Enfant de 10 ans, myopie connue, consultation pour renouveler les lunettes, aucun symptôme.",
    ),
    (
        "P3-16",
        "P3",
        "Femme de 75 ans, arthrose du genou connue, douleurs mécaniques stables depuis un an, marche avec une canne, pas de fièvre ni de gonflement aigu.",
    ),
]


LEVELS = {"P1": "urgence_maximale", "P2": "urgence_moderee", "P3": "differee"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-url", default="http://localhost:8001")
    parser.add_argument("--max-new-tokens", type=int, default=200, help="meme limite que l'API")
    args = parser.parse_args()
    model = VllmTriageModel(Settings(api_key="relecture", vllm_url=args.vllm_url, max_new_tokens=args.max_new_tokens))

    rows = []
    for case_id, level, case in CASES:
        # Meme prompt que l'API : la question, puis le niveau force en tete de la reponse.
        explanation = model.explain(case, QUESTION, LEVELS[level])
        rows.append(
            {
                "id": case_id,
                "situation": case,
                "niveau_justifie": level,
                "explication_modele": explanation,
                # Colonnes a remplir a la main.
                "coherence_avec_le_niveau_1_a_5": "",
                "ancrage_dans_la_situation_1_a_5": "",
                "exactitude_medicale_1_a_5": "",
                "invention_ou_conseil_dangereux_oui_non": "",
                "commentaire": "",
            }
        )
        print(f"{case_id} ({level}) : {explanation[:90]}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Point-virgule et BOM : le fichier s'ouvre directement dans Excel en francais, accents compris.
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Fichier : {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
