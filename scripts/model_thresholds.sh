# Sourced by the data scripts.
#   thresholds_file <model checkpoint dir>
# prints the model's tuned per label thresholds file. They are tuned with its
# val_pr_auc weights. Models trained before the confusions were renamed have it
# as confusion-val_loss, with the same contents. Prints the new name if it has
# neither, for the caller's missing file check
thresholds_file() {
    local new=$1/confusion-val_pr_auc-thresholds-matches.npz
    local old=$1/confusion-val_loss-thresholds-matches.npz
    if [[ ! -f "$new" && -f "$old" ]]; then
        echo "$old"
    else
        echo "$new"
    fi
}
