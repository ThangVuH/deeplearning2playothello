import pandas as pd
import numpy as np
import os
import sys
import h5py
import json
from tqdm import tqdm
from datetime import datetime
import h5py
import copy

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import sys
import copy
import time
import matplotlib.pyplot as plt
from datetime import datetime

import torch
import torch.nn as nn

from utile import get_legal_moves,is_legal_move,has_tile_to_flip

BOARD_SIZE=8

def initialze_board():
    board_stat_init=np.zeros((BOARD_SIZE,BOARD_SIZE))
    board_stat_init[3,3]=+1
    board_stat_init[4,4]=+1
    board_stat_init[3,4]=-1
    board_stat_init[4,3]=-1
    
    return board_stat_init


def input_seq_generator(board_stats_seq,length_seq):
    
    board_stat_init=initialze_board()

    if len(board_stats_seq) >= length_seq:
        input_seq=board_stats_seq[-length_seq:]
    else:
        input_seq=[board_stat_init]
        #Padding starting board state before first index of sequence
        for i in range(length_seq-len(board_stats_seq)-1):
            input_seq.append(board_stat_init)
        #adding the inital of game as the end of sequence sample
        for i in range(len(board_stats_seq)):
            input_seq.append(board_stats_seq[i])
            
    return input_seq

def find_best_move(move1_prob,legal_moves):

    best_move=legal_moves[0]
    max_score=move1_prob[legal_moves[0][0],legal_moves[0][1]]
    for i in range(len(legal_moves)):
        if move1_prob[legal_moves[i][0],legal_moves[i][1]]>max_score:
            max_score=move1_prob[legal_moves[i][0],legal_moves[i][1]]
            best_move=legal_moves[i]
    return best_move

def apply_flip(best_move,board_stat,NgBlackPsWhith):
    
    MOVE_DIRS = [(-1, -1), (-1, 0), (-1, +1),
             (0, -1),           (0, +1),
             (+1, -1), (+1, 0), (+1, +1)]

    for direction in MOVE_DIRS:
        if has_tile_to_flip(best_move, direction,board_stat,NgBlackPsWhith):
            i = 1
            while True:
                row = best_move[0] + direction[0] * i
                col = best_move[1] + direction[1] * i
                if board_stat[row][col] == board_stat[best_move[0], best_move[1]]:
                    break
                else:
                    board_stat[row][col] = board_stat[best_move[0], best_move[1]]
                    i += 1
                    
    return board_stat

    

if torch.cuda.is_available():
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")
    
def game(sys1,sys2):
    
    sys1_result=[0,0]
    sys2_result=[0,0]

    for g in [0,1]:
        # Two rounds would be played
        # First player1 starts game, and then Player2 starts the other game
        if g:
            conf={}
            conf['player1']= sys1
            conf['player2']= sys2
        else:
            conf={}
            conf['player2']= sys1
            conf['player1']= sys2    

        print(f"{conf['player1']} (black) against {conf['player2']} (white)")
        board_stat=initialze_board()

        moves_log=""
        board_stats_seq=[]
        pass2player=False

        while not np.all(board_stat) and not pass2player:

            NgBlackPsWhith=-1
            board_stats_seq.append(copy.copy(board_stat))
            # Checkpoints are TorchScript modules: self-contained, so a
            # student's model can be loaded here without importing their
            # networks_[student_number].py.
            model = torch.jit.load(conf['player1'],map_location=device)
            model.eval()

            input_seq_boards=input_seq_generator(board_stats_seq,model.len_inpout_seq)
            #if black is the current player the board should be multiplay by -1
            model_input=np.array([input_seq_boards])*-1
            move1_prob = model(torch.tensor(model_input).float().to(device))
            move1_prob=move1_prob.cpu().detach().numpy().reshape(8,8)

            legal_moves=get_legal_moves(board_stat,NgBlackPsWhith)

            if len(legal_moves)>0:

                best_move=find_best_move(move1_prob,legal_moves)
                #print(f"Black: {best_move} < from possible move {legal_moves}")

                board_stat[best_move[0],best_move[1]]=NgBlackPsWhith
                moves_log+=str(best_move[0]+1)+str(best_move[1]+1)

                board_stat=apply_flip(best_move,board_stat,NgBlackPsWhith)

            else:
                #print("Black pass")
                if moves_log[-2:]=="__":
                    pass2player=True
                moves_log+="__"


            NgBlackPsWhith=+1
            board_stats_seq.append(copy.copy(board_stat))
            model = torch.jit.load(conf['player2'],map_location=device)
            model.eval()

            input_seq_boards=input_seq_generator(board_stats_seq,model.len_inpout_seq)
            #if black is the current player the board should be multiplay by -1
            model_input=np.array([input_seq_boards])
            move1_prob = model(torch.tensor(model_input).float().to(device))
            move1_prob=move1_prob.cpu().detach().numpy().reshape(8,8)

            legal_moves=get_legal_moves(board_stat,NgBlackPsWhith)


            if len(legal_moves)>0:

                best_move = find_best_move(move1_prob,legal_moves)
                #print(f"White: {best_move} < from possible move {legal_moves}")

                board_stat[best_move[0],best_move[1]]=NgBlackPsWhith
                moves_log+=str(best_move[0]+1)+str(best_move[1]+1)

                board_stat=apply_flip(best_move,board_stat,NgBlackPsWhith)

            else:
                #print("White pass")
                if moves_log[-2:]=="__":
                    pass2player=True
                moves_log+="__"

        board_stats_seq.append(copy.copy(board_stat))
        #print("Moves log:",moves_log)

        if np.sum(board_stat)<0:
            print(f"Black {conf['player1']} is winner (with {-1*int(np.sum(board_stat))} points)")
            if g:
                sys1_result[0]+=1
                sys1_result[1]+=-1*int(np.sum(board_stat))
                sys2_result[1]+=int(np.sum(board_stat))
            else:
                sys2_result[0]+=1
                sys2_result[1]+=-1*int(np.sum(board_stat))
                sys1_result[1]+=int(np.sum(board_stat))
        elif np.sum(board_stat)>0:
            print(f"White {conf['player2']} is winner (with {int(np.sum(board_stat))} points)")
            if g:
                sys2_result[0]+=1
                sys2_result[1]+=int(np.sum(board_stat))
                sys1_result[1]+=-1*int(np.sum(board_stat))
            else:
                sys1_result[0]+=1
                sys1_result[1]+=int(np.sum(board_stat))
                sys2_result[1]+=-1*int(np.sum(board_stat))
        else:
            print(f"Draw ")
            
    return sys1_result,sys2_result
            

dir_results=sys.argv[1]

if len(sys.argv)>2:
    group=sys.argv[2]
else:
    group="all"
    
print(group)

import csv

students_csv = "../students_num.csv"
num2name_dict={}

if os.path.exists(students_csv):
    with open(students_csv) as f:
        DictReader_obj = csv.DictReader(f)
        for item in DictReader_obj:
            #student_num,first_name,last_name
            if group=="all" or item['group']==group:
                num2name_dict[item['student_num']]=item['last_name']+" "+item['first_name']
                num2name_dict[item['student_num'].replace("e","")]=item['last_name']+" "+item['first_name']
else:
    print(f"{students_csv} not found: using model filenames instead of student names, and keeping every model found.")

list_models=[net for net in os.listdir(dir_results) if net.endswith(".pt") and net.startswith("model_")]
if num2name_dict:
    # Only filter out unrecognised model files when we actually have a roster
    # to check them against; without one there is nothing to filter by.
    print([net for net in list_models if net[6:-3] not in num2name_dict], "are not valid name")
    list_models=[net for net in list_models if net[6:-3] in num2name_dict]


result={}
for modl in list_models:
    result[modl]=[0,0]

for m1 in tqdm(range(len(list_models))):
    for m2 in range(m1+1,len(list_models)):
        modl1=list_models[m1]
        modl2=list_models[m2]
        comm=f"python game.py {dir_results+modl1} {dir_results+modl2}"
        try:
            sys1_res,sys2_res=game(dir_results+modl1,dir_results+modl2)

            result[modl1][0]+=sys1_res[0]
            result[modl1][1]+=sys1_res[1]

            result[modl2][0]+=sys2_res[0]
            result[modl2][1]+=sys2_res[1]
        except Exception as e:
            print(f"Problem with {dir_results+modl1} or {dir_results+modl2}: {e}")
                      
players=sorted(result, key=lambda k: result[k][0]*100000+result[k][1],reverse=True)
print("\n\n"+"#"*20)
print("#"*20)
champion_key=players[0].replace("model_","").replace(".pt","")
print("Champion:",num2name_dict.get(champion_key,champion_key))
print("#"*20)
toplist=100
for ply in players:
    toplist-=1
    if ply.replace("model_","").replace(".pt","") in num2name_dict and toplist>0:
        name_ply=num2name_dict[ply.replace("model_","").replace(".pt","")]
    else:
        name_ply=ply.replace("model_","").replace(".pt","")
    if result[ply]!=[0,0]:
        print(name_ply,result[ply])
    else:
        print(name_ply,", your model is not valid!")
print("\n\n\n")
print("#"*20)
toplist=0
for ply in players:
    toplist-=1
    if ply.replace("model_","").replace(".pt","") in num2name_dict and toplist>0:
        name_ply=num2name_dict[ply.replace("model_","").replace(".pt","")]
    else:
        name_ply=ply.replace("model_","").replace(".pt","")
    if result[ply]!=[0,0]:
        print(name_ply,result[ply])
    else:
        print(name_ply,", your model is not valid!")
        
print("\n\n\n")
print("#"*20)
# print(sorted(result.items(), key=lambda (k, v): v[0]))
