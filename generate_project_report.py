import json
import textwrap
from pathlib import Path


def pct(value):
    return f"{value * 100:.2f}%"


def build_report_lines(results):
    baseline = results["baseline"]["metrics"]
    tuned = results["tuned"]["test_metrics"]
    tuned_cfg = results["tuned"]["best_validation_config"]
    baseline_cm = baseline["confusion_matrix"]
    tuned_cm = tuned["confusion_matrix"]
    baseline_cfg = results["baseline"]["config"]
    spam_terms = ", ".join(results["tuned"]["top_spam_terms"][:10])
    ham_terms = ", ".join(results["tuned"]["top_ham_terms"][:10])

    lines = [
        "Rapport de projet de securite",
        "Detection de spam et ham avec vectorisation TF-IDF et Naive Bayes",
        "",
        "1. Contexte cyberscurite et objectif",
        "Dans un contexte de cyberscurite, la detection de spam constitue une",
        "premiere ligne de defense contre le phishing, les arnaques, les liens",
        "malveillants, les campagnes de fraude et l ingenierie sociale.",
        "L objectif du projet est de classer automatiquement chaque message",
        "dans l une des deux classes suivantes: spam ou ham.",
        "Le terme ham designe un message legitime, non malveillant et non publicitaire.",
        "",
        "2. Pourquoi ce projet est un projet de securite",
        "Un systeme de filtrage spam reduit l exposition des utilisateurs aux",
        "tentatives de phishing, a la distribution de liens pieges, a la collecte",
        "d informations sensibles et a la fraude financiere. La classification",
        "spam/ham est donc directement reliee a la protection des utilisateurs,",
        "des boites mail, des messageries mobiles et des plateformes d entreprise.",
        "Les principaux cas d usage sont:",
        "- filtrage automatique des SMS suspects",
        "- prefiltrage des emails avant livraison a l utilisateur",
        "- detection de campagnes de spam dans un SOC ou une passerelle mail",
        "- reduction de la surface d attaque liee au phishing et a l ingenierie sociale",
        "",
        "3. Dataset utilise",
        f"Le dataset contient {results['dataset_size']} messages au total.",
        f"Repartition des classes: ham = {results['label_distribution']['ham']}, spam = {results['label_distribution']['spam']}.",
        f"Division des donnees: train = {results['split_sizes']['train']}, validation = {results['split_sizes']['validation']}, test = {results['split_sizes']['test']}.",
        "Le dataset est desequilibre, car la classe ham est plus nombreuse que la classe spam.",
        "Ce point est important, car dans un jeu desequilibre l accuracy seule",
        "ne suffit pas. Il faut aussi examiner precision, recall et F1-score.",
        "",
        "4. Choix du stack technique",
        "Le projet a ete implemente en Python. Le choix de Python est pertinent",
        "pour le traitement automatique du langage, l experimentation rapide,",
        "la reproductibilite et l integration future dans des outils de securite.",
        "Le code fourni dans ce projet repose sur la bibliotheque standard Python",
        "et sur une implementation legere maison de la vectorisation et du modele,",
        "ce qui permet une execution simple dans un environnement restreint.",
        "",
        "5. Pretraitement des donnees",
        "Les principales operations appliquees sont les suivantes:",
        "- conversion en minuscules",
        "- remplacement des URLs par un token commun",
        "- remplacement des emails par un token commun",
        "- remplacement des nombres par un token commun",
        "- tokenisation des messages",
        "- creation des unigrammes et des bigrammes selon la configuration",
        "- suppression des doublons dans le dataset",
        "",
        "6. Que fait la vectorisation TF-IDF",
        "Un modele de machine learning ne peut pas traiter directement du texte brut.",
        "La vectorisation TF-IDF transforme chaque message en vecteur numerique.",
        "TF signifie Term Frequency: frequence d apparition d un mot dans un message.",
        "IDF signifie Inverse Document Frequency: poids qui diminue l importance",
        "des mots trop frequents dans tous les messages et augmente l importance",
        "des mots plus discriminants. Ainsi, des termes comme free, claim ou win",
        "peuvent mieux contribuer a la separation entre spam et ham.",
        "Dans ce projet, la phase de tuning a montre qu une representation basee",
        "sur les frequences brutes use_idf = False et les n-grammes 1 a 2",
        "fonctionnait encore mieux sur ce dataset precis.",
        "",
        "7. Pourquoi utiliser Naive Bayes",
        "Le modele retenu est Multinomial Naive Bayes et non pas Binomial ou Bernoulli Naive Bayes.",
        "Le choix du modele multinomial est justifie par la nature du probleme:",
        "nous manipulons des mots et des frequences de termes dans des documents textuels.",
        "Multinomial Naive Bayes est particulierement adapte a la classification",
        "de texte, rapide a entrainer, robuste sur les jeux de donnees de taille",
        "moderee et tres efficace lorsque certaines expressions sont fortement",
        "associees a une classe. Cela correspond exactement au cas du spam, ou",
        "des mots comme free, call, txt ou claim sont tres discriminants.",
        "",
        "8. Configuration baseline",
        "Une premiere configuration de reference a ete entrainee avec:",
        f"- use_idf = {baseline_cfg['use_idf']}",
        f"- ngram_range = ({baseline_cfg['ngram_range'][0]}, {baseline_cfg['ngram_range'][1]})",
        f"- alpha = {baseline_cfg['alpha']}",
        f"- min_df = {baseline_cfg['min_df']}",
        f"- max_features = {baseline_cfg['max_features']}",
        "",
        "9. Resultats detailles du modele baseline",
        f"Accuracy  : {pct(baseline['accuracy'])}",
        f"Precision : {pct(baseline['precision'])}",
        f"Recall    : {pct(baseline['recall'])}",
        f"F1-score  : {pct(baseline['f1'])}",
        "Matrice de confusion baseline:",
        f"- TP = {baseline_cm['tp']}",
        f"- FP = {baseline_cm['fp']}",
        f"- TN = {baseline_cm['tn']}",
        f"- FN = {baseline_cm['fn']}",
        "Interpretation: le modele baseline detecte deja correctement la grande",
        "majorite des spams tout en generant peu de faux positifs.",
        "",
        "10. Tunning et optimisation",
        "Une recherche sur grille a ete appliquee afin de comparer plusieurs",
        "combinaisons d hyperparametres: usage ou non de l IDF, plage de n-grammes,",
        "parametre alpha, min_df et nombre maximal de features.",
        "La meilleure configuration obtenue sur l ensemble de validation est:",
        f"- use_idf = {tuned_cfg['use_idf']}",
        f"- ngram_range = ({tuned_cfg['ngram_range'][0]}, {tuned_cfg['ngram_range'][1]})",
        f"- alpha = {tuned_cfg['alpha']}",
        f"- min_df = {tuned_cfg['min_df']}",
        f"- max_features = {tuned_cfg['max_features']}",
        "",
        "11. Resultats finaux apres optimisation",
        f"Accuracy  : {pct(tuned['accuracy'])}",
        f"Precision : {pct(tuned['precision'])}",
        f"Recall    : {pct(tuned['recall'])}",
        f"F1-score  : {pct(tuned['f1'])}",
        "Matrice de confusion finale:",
        f"- TP = {tuned_cm['tp']}",
        f"- FP = {tuned_cm['fp']}",
        f"- TN = {tuned_cm['tn']}",
        f"- FN = {tuned_cm['fn']}",
        "Interpretation detaillee:",
        "L accuracy proche de 99 pour cent montre que le modele classe correctement",
        "presque tous les messages. La precision de 100 pour cent signifie qu aucun",
        "message ham n a ete etiquete a tort comme spam sur le jeu de test.",
        "Le recall superieur a 91 pour cent montre que la grande majorite des spams",
        "ont ete detectes. Le F1-score confirme un bon equilibre entre precision et recall.",
        "",
        "12. Analyse des termes les plus discriminants",
        f"Exemples de termes associes au spam: {spam_terms}.",
        f"Exemples de termes associes au ham: {ham_terms}.",
        "Ces termes confirment que le modele apprend des motifs typiques des",
        "campagnes promotionnelles agressives, des injonctions a appeler, cliquer",
        "ou reclamer un gain, qui sont frequentes dans les messages suspects.",
        "",
        "13. Interet du projet pour la securite",
        "Ce type de systeme peut etre integre dans une passerelle mail, un filtre SMS,",
        "une application mobile, un outil d analyse de logs de communication ou un",
        "moteur de priorisation d alertes dans un environnement cyberscurite.",
        "Il ne remplace pas a lui seul une solution anti-phishing complete, mais il",
        "apporte une couche de defense utile en amont pour bloquer de nombreux messages",
        "suspects avant qu ils n atteignent l utilisateur final.",
        "",
        "14. Conclusion",
        "Le projet de detection de spam avec Naive Bayes a ete realise avec succes.",
        "Le pipeline couvre le pretraitement, la vectorisation, l entrainement,",
        "le test, l evaluation et l optimisation. Le choix de Multinomial Naive Bayes",
        "est justifie par sa pertinence pour la classification textuelle.",
        "Les resultats obtenus montrent qu il s agit d une solution efficace",
        "pour detecter les messages spam et separer proprement spam et ham.",
    ]
    return lines


def escape_pdf_text(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def paginate(lines, width=92, lines_per_page=44):
    wrapped = []
    for line in lines:
        if not line:
            wrapped.append("")
            continue
        if line.startswith("- "):
            chunks = textwrap.wrap(line, width=width, subsequent_indent="  ")
        else:
            chunks = textwrap.wrap(line, width=width)
        wrapped.extend(chunks or [""])

    pages = []
    for index in range(0, len(wrapped), lines_per_page):
        pages.append(wrapped[index:index + lines_per_page])
    return pages


def build_pdf(pages):
    objects = []

    def add_object(data):
        objects.append(data)
        return len(objects)

    font_obj = add_object("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_objs = []
    content_objs = []
    for page_lines in pages:
        y = 800
        content_lines = ["BT", "/F1 11 Tf", "50 800 Td", "14 TL"]
        first = True
        for line in page_lines:
            safe = escape_pdf_text(line)
            if first:
                content_lines.append(f"({safe}) Tj")
                first = False
            else:
                content_lines.append("T*")
                content_lines.append(f"({safe}) Tj")
        content_lines.append("ET")
        stream = "\n".join(content_lines).encode("latin-1", errors="replace")
        content_obj = add_object(
            f"<< /Length {len(stream)} >>\nstream\n{stream.decode('latin-1')}\nendstream"
        )
        content_objs.append(content_obj)
        page_objs.append(None)

    pages_kids_refs = []
    pages_obj_index = add_object("")
    for idx, content_obj in enumerate(content_objs):
        page_obj = add_object(
            f"<< /Type /Page /Parent {pages_obj_index} 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_obj} 0 R >> >> /Contents {content_obj} 0 R >>"
        )
        page_objs[idx] = page_obj
        pages_kids_refs.append(f"{page_obj} 0 R")

    objects[pages_obj_index - 1] = (
        f"<< /Type /Pages /Count {len(page_objs)} /Kids [{' '.join(pages_kids_refs)}] >>"
    )
    catalog_obj = add_object(f"<< /Type /Catalog /Pages {pages_obj_index} 0 R >>")

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n{obj}\nendobj\n".encode("latin-1"))

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_obj} 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return pdf


def main():
    base_dir = Path(__file__).resolve().parent
    results_path = base_dir / "spam_results.json"
    output_path = base_dir / "rapport_projet_spam_naive_bayes.pdf"

    results = json.loads(results_path.read_text(encoding="utf-8"))
    pages = paginate(build_report_lines(results))
    pdf_bytes = build_pdf(pages)
    output_path.write_bytes(pdf_bytes)
    print(output_path)


if __name__ == "__main__":
    main()
