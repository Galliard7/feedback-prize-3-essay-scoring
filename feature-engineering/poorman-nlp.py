#####################
# Load libraries
#####################

import sys
sys.path.append('../input/iterativestratification')
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

import numpy as np
import pandas as pd
from scipy import stats
from collections import Counter

import re
import nltk
import string
from textblob import TextBlob
from nltk.corpus import stopwords
stopw = set(stopwords.words('english'))

import gc
import pickle
from tqdm import tqdm
tqdm.pandas()



#####################
# Competition metric
#####################

def mcrmse(y_true,y_pred):
    from sklearn.metrics import mean_squared_error
    tgtCols = ['cohesion', 'syntax', 'vocabulary','phraseology', 'grammar', 'conventions']
    rmse_scores = []
    for i in range(len(tgtCols)):
        rmse_scores.append(np.sqrt(mean_squared_error(y_true[:,i],y_pred[:,i])))
    return np.mean(rmse_scores)


#####################
# Create CV folds
#####################

def create_folds(data, num_splits):
    import sys
    sys.path.append('../input/iterativestratification')
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    data["kfold"] = -1

    mskf = MultilabelStratifiedKFold(n_splits=num_splits, shuffle=True, random_state=42)
    labels = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
    data_labels = data[labels].values

    for f, (t_, v_) in enumerate(mskf.split(data, data_labels)):
        data.loc[v_, "kfold"] = f + 1

    return data


#####################
# Basic Features 
#####################

def BasicFeatEng(df):
    
    # Letters
    df['basic_num_letters'] = df['full_text'].progress_apply(lambda x: len(x))
    df['basic_num_capitalized'] = df['full_text'].progress_apply(lambda x: sum([letter.isupper() for letter in x]))
    df['basic_num_numeric'] = df['full_text'].progress_apply(lambda x: sum([letter.isdigit() for letter in x]))
    df['basic_num_spaces'] = df['full_text'].progress_apply(lambda x: len([letter for letter in x if letter == ' ']))
    df['basic_num_notalnum'] = df['full_text'].progress_apply(lambda x: len([letter for letter in x if not letter.isalnum()]))
    df['basic_num_notalnum_nospace'] = df['full_text'].progress_apply(lambda x: len([letter for letter in x if not letter.isalnum() and letter != ' ']))
    
    # Special characters
    df['basic_numpunctuations'] = df['full_text'].progress_apply(lambda x: len([letter for letter in x if letter in string.punctuation]))
    df['basic_numescapechars'] = df['full_text'].progress_apply(lambda x: len([letter for letter in x if not letter.isalnum() and ' ' not in letter and letter not in string.punctuation]))
    
    # Words
    df['basic_num_words'] = df['full_text'].progress_apply(lambda x: len([word for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' ']]))
    df['basic_num_stopw'] = df['full_text'].progress_apply(lambda x: len([word for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' '] and word.lower() in stopw]))
    df['basic_stopw_word_ratio'] = np.where(df['basic_num_words']!=0, df['basic_num_stopw'] / df['basic_num_words'], 0)
    df['basic_num_alnum_words'] = df['full_text'].progress_apply(lambda x: len([word for word in re.split('\. |\n\n|\n| ', x) if word.isalnum() and any(map(str.isdigit, word))]))
    df['basic_num_uniqwords'] = df['full_text'].progress_apply(lambda x: len(set([word for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' ']])))
    df['basic_maxwordlen'] = df['full_text'].progress_apply(lambda x: max([len(word) for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' ']]))
    df['basic_minwordlen'] = df['full_text'].progress_apply(lambda x: min([len(word) for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' '] and word.lower() not in stopw]))
    df['basic_avgwordlen'] = df['full_text'].progress_apply(lambda x: round(np.mean([len(word) for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' ']])))
    df['basic_avgwordlen_nostopw'] = df['full_text'].progress_apply(lambda x: round(np.mean([len(word) for word in re.split('\. |\n\n|\n| ', x) if word not in ['',' '] and word.lower() not in stopw])))
    
    # Sentences
    df['basic_num_sentences'] = df['full_text'].progress_apply(lambda x: len(re.split('\. |\n\n|\n', x)))
    df['basic_cap_sent_ratio'] = np.where(df['basic_num_sentences']!=0, df['basic_num_capitalized'] / df['basic_num_sentences'], 0)
    df['basic_maxlensentence_letters'] = df['full_text'].progress_apply(lambda x: max([len(sent) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_maxlensentence_words'] = df['full_text'].progress_apply(lambda x: max([len(sent.split(' ')) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_maxlensentence_uniqwords'] = df['full_text'].progress_apply(lambda x: max([len(set(sent.split(' '))) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_minlensentence_letters'] = df['full_text'].progress_apply(lambda x: min([len(sent) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_minlensentence_words'] = df['full_text'].progress_apply(lambda x: min([len(sent.split(' ')) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_minlensentence_uniqwords'] = df['full_text'].progress_apply(lambda x: min([len(set(sent.split(' '))) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_maxlensentence_words_nostopw'] = df['full_text'].progress_apply(lambda x: max([len([word for word in sent.split(' ') if word.lower() not in stopw]) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_minlensentence_words_nostopw'] = df['full_text'].progress_apply(lambda x: min([len([word for word in sent.split(' ') if word.lower() not in stopw]) for sent in re.split('\. |\n\n|\n', x)]))
    df['basic_avglensentence_words'] = df['full_text'].progress_apply(lambda x: round(np.mean([len(sent.split(' ')) for sent in re.split('\. |\n\n|\n', x)])))
    df['basic_xSent'] = np.where(df['basic_avglensentence_words']!=0, df['basic_num_words'] / df['basic_avglensentence_words'], 0)
    df['basic_Sent-xSent'] = df['basic_num_sentences'] - df['basic_xSent'] 
    df['basic_medlensentence_words'] = df['full_text'].progress_apply(lambda x: round(np.median([len(sent.split(' ')) for sent in re.split('\. |\n\n|\n', x)])))

    # Paragraphs
    df['basic_num_paragraphs'] = df['full_text'].progress_apply(lambda x: len(re.split('\n\n|\n', x)))
    df['basic_maxlenpara_letters'] = df['full_text'].progress_apply(lambda x: max([len(para) for para in re.split('\n\n|\n', x)]))
    df['basic_maxlenpara_words'] = df['full_text'].progress_apply(lambda x: max([len(para.split(' ')) for para in re.split('\n\n|\n', x)]))
    df['basic_maxlenpara_uniqwords'] = df['full_text'].progress_apply(lambda x: max([len(set(para.split(' '))) for para in re.split('\n\n|\n', x)]))
    df['basic_minlenpara_letters'] = df['full_text'].progress_apply(lambda x: min([len(para) for para in re.split('\n\n|\n', x)]))
    df['basic_minlenpara_words'] = df['full_text'].progress_apply(lambda x: min([len(para.split(' ')) for para in re.split('\n\n|\n', x)]))
    df['basic_minlenpara_uniqwords'] = df['full_text'].progress_apply(lambda x: min([len(set(para.split(' '))) for para in re.split('\n\n|\n', x)]))
    df['basic_maxlenpara_sents'] = df['full_text'].progress_apply(lambda x: max([len(re.split('\. |\n\n|\n', para)) for para in re.split('\n\n|\n', x)]))
    df['basic_minlenpara_sents'] = df['full_text'].progress_apply(lambda x: min([len(re.split('\. |\n\n|\n', para)) for para in re.split('\n\n|\n', x)]))
    df['basic_avglenpara_words'] = df['full_text'].progress_apply(lambda x: round(np.mean([len(para.split(' ')) for para in re.split('\n\n|\n', x)])))
    df['basic_medlenpara_words'] = df['full_text'].progress_apply(lambda x: round(np.median([len(para.split(' ')) for para in re.split('\n\n|\n', x)])))
    
    # POS
    df[['basic_pos_nn_count','basic_pos_pr_count','basic_pos_vb_count','basic_pos_jj_count','basic_pos_uh_count','basic_pos_cd_count']] = df['full_text'].progress_apply(pos_count)

    return df


#####################
# Parts of Speech
#####################

def pos_count(sent):
    nn_count = 0   #Noun
    pr_count = 0   #Pronoun
    vb_count = 0   #Verb
    jj_count = 0   #Adjective
    uh_count = 0   #Interjection
    cd_count = 0   #Numerics
    
    sent = nltk.word_tokenize(sent)
    sent = nltk.pos_tag(sent)

    for token in sent:
        if token[1] in ['NN','NNP','NNS']:
            nn_count += 1

        if token[1] in ['PRP','PRP$']:
            pr_count += 1

        if token[1] in ['VB','VBD','VBG','VBN','VBP','VBZ']:
            vb_count += 1

        if token[1] in ['JJ','JJR','JJS']:
            jj_count += 1

        if token[1] in ['UH']:
            uh_count += 1

        if token[1] in ['CD']:
            cd_count += 1
    
    return pd.Series([nn_count, pr_count, vb_count, jj_count, uh_count, cd_count])


#####################
# NLP Embeddings
#####################

def sent2vec(text, embeddings_index):
    words = nltk.word_tokenize(text)
    words = [w for w in words if w.isalpha()]
    
    M = []
    for w in words:
        try:
            M.append(embeddings_index[w])
        except:
            M.append(embeddings_index['unk'])
            continue
    
    M = np.array(M)
    v = M.sum(axis=0)
    if type(v) != np.ndarray:
        return np.zeros(300)
    
    return v / np.sqrt((v ** 2).sum())


def nlpEmbed(df, mode):
    
    df.set_index('text_id', inplace=True)
    
    if mode == 'glove':
        with open("../input/nlp-word-embeddings/Glove_Embeddings.txt", 'rb') as handle: 
            data = handle.read()

        embeddings_index = pickle.loads(data)['glove_embeddings_index']
        
        glove_vec = [sent2vec(x, embeddings_index) for x in tqdm(df["full_text"].values)]
        col_list = ['glove_'+str(i) for i in range(300)]
        glove_vec_df = pd.DataFrame(np.array(glove_vec), columns=col_list, index=df.index)

        df = pd.merge(df, glove_vec_df, how="inner", on="text_id", sort=False)

        del glove_vec, glove_vec_df, embeddings_index
        _ = gc.collect()
    
    if mode == 'fasttext':
        with open("../input/nlp-word-embeddings/FastText_Embeddings.txt", 'rb') as handle: 
            data = handle.read()

        embeddings_index = pickle.loads(data)['fasttext_embeddings_index']
        
        fasttext_vec = [sent2vec(x, embeddings_index) for x in tqdm(df["full_text"].values)]
        col_list = ['fasttext_'+str(i) for i in range(300)]
        fasttext_vec_df = pd.DataFrame(np.array(fasttext_vec), columns=col_list, index=df.index)
        
        df = pd.merge(df, fasttext_vec_df, how="inner", on="text_id", sort=False)
        
        del fasttext_vec, fasttext_vec_df, embeddings_index
        _ = gc.collect()
        
    
    df = df.reset_index(drop=False)
    return df


#####################
# TextBlob Features
#####################

def blobFeats(df):
    df['blob_polarity'] = df['full_text'].progress_apply(lambda x: TextBlob(x).sentiment.polarity)
    df['blob_subjectivity'] = df['full_text'].progress_apply(lambda x: TextBlob(x).sentiment.subjectivity)

    df['blob_num_words'] = df['full_text'].progress_apply(lambda x: len(TextBlob(x).words))
    df['blob_num_uniqwords'] = df['full_text'].progress_apply(lambda x: len(set(TextBlob(x).words)))
    df['blob_num_dupwords'] = df['blob_num_words'] - df['blob_num_uniqwords']
    df['blob_maxnumrepeat_words'] = df['full_text'].progress_apply(lambda x: max(list(Counter(list(TextBlob(x).words)).values())))

    df['blob_num_sentences'] = df['full_text'].progress_apply(lambda x: len(TextBlob(x).sentences))

    df['blob_num_nounphrases'] = df['full_text'].progress_apply(lambda x: len(TextBlob(x).noun_phrases))
    df['blob_num_uniqnounphrases'] = df['full_text'].progress_apply(lambda x: len(set(TextBlob(x).noun_phrases)))
    df['blob_num_dupnounphrases'] = df['blob_num_nounphrases'] - df['blob_num_uniqnounphrases']
    df['blob_maxnumrepeat_nounphrases'] = df['full_text'].progress_apply(lambda x: max(list(Counter(list(TextBlob(x).noun_phrases)).values())) if len(list(Counter(list(TextBlob(x).noun_phrases)).values()))>0 else 0)

    return df