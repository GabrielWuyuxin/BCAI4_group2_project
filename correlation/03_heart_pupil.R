# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("03_heart_pupil", "heart_exploration", "pupil_exploration", "Exploration heart rate", "Exploration pupil size", "0.1402", "0.00013", TRUE)
