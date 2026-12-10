# Goal
I want to perform analyses about the rates of intersections between an STR reference panel and distinct functional genomics assays.

This folder contains analysis pertaining to this goal.

# Overview

## Data
Functional genomics assays will be taken from a range of sources, such as ENCODE. One form of the pipeline we will go directly off of peak files
STR reference panels will use HipSTR.

## 00_data_download
This directory will contain the scripts or notebooks for downloading data.

### 00_fetch_encode

I want you to create a set of tools which download functional genomics data from ENCODE.
These downloads will be organized from a json stored in /expanse/projects/gymreklab/jsilverman/15_STR_functional_genomics/00_data_download/download_requests/
These should define the fields of what is being searched for, what files to download, and where to place them.

## 01_compute_peak_overlaps

This directory will have code for performing the actual analyses of interest.
The primary thing here will just be computing overlaps of peak files with defined STR panels.

This will be similar to analyses performed in /expanse/projects/gymreklab/jsilverman/STR_ChIP_intersection, for cases when that analysis just looked at overlaps with a bed file.

The parameters organizing a specifc run will be defined in the run_params of this.

## 02_compare_rates_overlap

This is TBD, but will primarily focus on visualizing and further analyzing the overlap results from 01 across conditions and experiments.







